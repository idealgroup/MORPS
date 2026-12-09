//! **A child's verifier as its parent's setup and prover read it**
//! (`docs/recursion.md` §2.6): one forward scan of the child's
//! compiled tape under its marks ([`plan`]), no row built. It holds the
//! layout of `z` ([`Widths`], the placement's cells), each call's role,
//! cells and point, the point cells' sources, and the rows' counts; what
//! a parent gathers a child's `z` by ([`Plan::gathered`]) and its SC
//! consumer's shape is made of. The rows themselves are `V` and `R`,
//! which keygen writes from the pass ([`super::views`]) and a parent
//! checks `z` against ([`holds`]).

use super::*;
use morps_field::ZipEq;

/// **One coordinate of a call's point**, as the parent holds it: a
/// constant of the tape, or a point cell ([`Plan::points`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coord {
    /// A constant.
    Const(F128),
    /// Point cell `j`.
    Cell(u32),
}

/// **One call of the child's tape**, as its parent holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanCall {
    /// The leaf's registry id.
    pub id: String,
    /// Its param.
    pub param: Box<[F128]>,
    /// Its role ([`Role`]).
    pub role: Role,
    /// The cells holding its outputs: `Z` cells for a deferred call, `P`
    /// cells for a parent scalar; none for a linear map.
    pub outs: Box<[Col]>,
    /// Its point: a deferred call's or a parent scalar's every argument, a
    /// vector MLE's point's coordinates; none for a linear map.
    pub point: Box<[Coord]>,
}

/// **A child's verifier, shape alone** (the module's header): what a
/// parent's setup and prover read of it. A function of the child's
/// artifact and the placement of its transcript.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The width of each block of `z`: its checks decided (one flag cell),
    /// its point cells sent.
    pub widths: Widths,
    /// Its transcript on its tiles ([`Placement`]).
    pub place: Placement,
    /// Each call, in call order.
    pub calls: Box<[PlanCall]>,
    /// What each deferred call reads, one per `Z` cell, in `Z` order
    /// (`docs/recursion.md` §4.1).
    pub owed: Box<[DeferredCall]>,
    /// **The point cells' sources**, in `P` order ([`PBlock::point`]):
    /// each distinct non-constant argument of a deferred call, then the
    /// cell point's coordinates, the fold's `α` and the vector MLEs'
    /// points, a source once, at its first appearance.
    pub points: Box<[Source]>,
    /// The cell point `α‖ξ`, LSB-first, as point cells: the query set's
    /// fold point, then `pcs.row_mle`'s arguments.
    pub cell: Box<[u32]>,
    /// The rows' counts.
    pub rows: RowCounts,
    /// Each vector MLE's rows block, in call order:
    /// `log₂` of its rows, its point's coordinates.
    pub vblocks: Box<[u32]>,
}

/// **A child's system's rows, counted** (`docs/recursion.md` §2.4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowCounts {
    /// The constrained rows: the product cells', the gated (one a check),
    /// the nulled and the zero rows (the placement's, then one a point cell).
    pub constrained: u32,
    /// Virtual rows: the products no cell holds, and one a tie.
    pub vrows: u32,
    /// Ties: the linear nodes the marks commit.
    pub ties: u32,
}

impl RowCounts {
    /// The constrained rows padded to a power of two.
    pub fn constrained_cube(&self) -> usize {
        self.constrained.next_power_of_two() as usize
    }
}

/// **Where each vector block starts**, after `start` rows, the blocks of
/// `2^log_len` rows packed by [`crate::system::pack_descending`]; and the
/// row past the last.
pub fn vblock_bases(start: usize, log_lens: impl ExactSizeIterator<Item = u32>) -> (Vec<u32>, u32) {
    let (bases, end) = crate::system::pack_descending(start, &log_lens.map(|l| l as usize).collect::<Vec<_>>());
    (bases.into_iter().map(|b| b as u32).collect(), end as u32)
}

/// The row variables of rows ending at `end`, with `app`'s block past them.
pub fn nu_view_with(end: u32, app: &AppRows) -> usize {
    if app.shape.is_none() { log2_ceil(end as usize) } else { log2_ceil(app.base(end) as usize + (1usize << app.lg_block())) }
}

impl Plan {
    /// Where each vector block starts ([`vblock_bases`]), and the row past
    /// the last.
    pub fn vblock_bases(&self) -> (Vec<u32>, u32) {
        vblock_bases(self.rows.constrained_cube() + self.rows.vrows as usize, self.vblocks.iter().copied())
    }

    /// Row variables of one view, with `app`'s block past the child
    /// verifier's rows.
    pub fn nu_view_with(&self, app: &AppRows) -> usize {
        nu_view_with(self.vblock_bases().1, app)
    }

    /// **`z` gathered from a run of `tape`** (`docs/zk-pads.md`
    /// §12.2): `vals` its node values, `atoms` its atoms with every call
    /// made, `inputs` the tape's, `live` the flag. Each `Aux` cell is the
    /// value at its mark; the challenges, messages, inputs and calls'
    /// outputs are copied in, and each point cell is its [`Source`]'s
    /// value.
    ///
    /// # Errors
    ///
    /// Values, atoms or inputs that are not this tape's.
    pub fn gathered(&self, tape: &Tape, vals: &[F128], atoms: &Atoms<F128>, inputs: &[F128], live: F128) -> Result<Vec<F128>, String> {
        let w = &self.widths;
        if vals.len() != tape.dag.len()
            || tape.marks.len() != w.aux as usize
            || (atoms.challenges.len(), atoms.msgs.len(), inputs.len()) != (self.place.ch_at.len(), self.place.msg_at.len(), w.p.inputs as usize)
        {
            return Err("padded wiring: the run, the marks, the atoms or the inputs are not this plan's".into());
        }
        let mut z = vec![F128::ZERO; w.len() as usize];
        let at = |b: Block, i: u32| w.at(Col::new(b, i)) as usize;
        z[at(Block::One, 0)] = F128::ONE;
        for (&c, v) in self.place.ch_at.iter().zip_eq(&atoms.challenges) {
            z[at(Block::Ch, c)] = *v;
        }
        for (&m, v) in self.place.msg_at.iter().zip_eq(&atoms.msgs) {
            z[at(Block::Msg, m)] = *v;
        }
        for (i, v) in inputs.iter().enumerate() {
            z[at(Block::P, i as u32)] = *v;
        }
        z[at(Block::P, w.p.flag())] = live;
        for (c, call) in self.calls.iter().enumerate().filter(|(_, c)| !c.outs.is_empty()) {
            let outs = atoms
                .leaves
                .get(c)
                .filter(|o| o.len() == call.outs.len())
                .ok_or_else(|| format!("padded wiring: call {c} did not return its {} outputs", call.outs.len()))?;
            for (col, v) in call.outs.iter().zip_eq(outs) {
                z[w.at(*col) as usize] = *v;
            }
        }
        let off = w.offset(Block::Aux) as usize;
        for (c, m) in tape.marks.iter().enumerate() {
            z[off + c] = vals[m.index()];
        }
        for (j, s) in self.points.iter().enumerate() {
            z[at(Block::P, w.p.point(j as u32))] = match *s {
                Source::Node(n) => vals[n.index()],
                Source::Out(c, o) => {
                    atoms.leaves.get(c as usize).and_then(|v| v.get(o as usize)).copied().ok_or_else(|| format!("padded wiring: no output {c}.{o}"))?
                }
                Source::Ch(k) => atoms.challenges[k as usize],
            };
        }
        Ok(z)
    }
}

/// **A child's plan** (the module's header): `tape`, canonical and marked,
/// its node records counted by kind `nodes` (its artifact's header,
/// `morps_core::artifact::Kinds`), its transcript placed by `place`, the
/// roles `kinds` gives its calls, and `fold` the challenges of its query
/// step's fold `α`, in squeeze order. The rows are counted by kind, the
/// node table not walked: every product and mark is one the roots reach,
/// which a validating setup checks ([`reached`], L15); the point cells are
/// the sources its parent reads, each once by identity (a challenge, a
/// call's output, else a node; the canonical form makes equal forms one
/// node, `docs/verifier-artifact-format.md` §4).
///
/// # Errors
///
/// A call with no role or a deferred call of no matrix or one output, a
/// point the parent reads that is no challenge, or a challenge the
/// placement does not hold.
pub fn plan(tape: &Tape, nodes: Kinds, kinds: &LeafTable, place: Placement, fold: &[u32]) -> Result<Plan, String> {
    let calls = pass::Calls::of(tape, kinds)?;
    // The points, in their order: each a source once, at its first.
    let mut index: std::collections::HashMap<Source, u32> = std::collections::HashMap::new();
    let mut points: Vec<Source> = Vec::new();
    let mut cell_of = |s: Source| {
        *index.entry(s).or_insert_with(|| {
            points.push(s);
            points.len() as u32 - 1
        })
    };
    let args = |c: usize| args_of(tape, c);
    let ch = |j: u32| {
        place
            .ch_at
            .get(j as usize)
            .map(|_| Source::Ch(j))
            .ok_or_else(|| format!("padded wiring: the parent reads challenge {j}, which the tape does not squeeze"))
    };
    let read = |s: Result<Source, F128>, what: &str| match s {
        Ok(Source::Ch(j)) => ch(j),
        _ => Err(format!("padded wiring: {what} reads a coordinate that is no challenge of the child")),
    };
    let (mut point, mut owed): (Vec<Vec<Coord>>, Vec<DeferredCall>) = (vec![Vec::new(); tape.calls.len()], Vec::new());
    for (c, call) in tape.calls.iter().enumerate().filter(|&(c, _)| calls.roles[c] == Role::Deferred) {
        let digest = tape
            .matrix_of(call)
            .filter(|_| call.outs == 1)
            .ok_or_else(|| format!("padded wiring: deferred call {c} ({}) is not one output on a matrix", call.id))?;
        owed.push(DeferredCall { id: call.id.clone(), param: call.param.clone(), digest: *digest });
        point[c] = args(c).into_iter().map(|s| s.map_or_else(Coord::Const, |s| Coord::Cell(cell_of(s)))).collect();
    }
    let row = tape.calls.iter().position(|c| c.id == morps_artifact::leaf::ROW_MLE);
    let mut cell = Vec::new();
    if let (Some(r), Some(q)) = (row, tape.query_sets.first()) {
        let coords = q.point.iter().map(|&j| ch(j)).chain(args(r).into_iter().map(|s| read(s, "the cell point"))).collect::<Result<Vec<_>, _>>()?;
        cell = coords.into_iter().map(&mut cell_of).collect();
        point[r] = cell[q.point.len()..].iter().map(|&j| Coord::Cell(j)).collect();
    }
    for &c in fold.iter().rev() {
        cell_of(ch(c)?);
    }
    let mut vblocks = Vec::new();
    for (c, call) in tape.calls.iter().enumerate().filter(|&(c, _)| calls.roles[c] == Role::VectorMle) {
        let n_vec = pass::Calls::vec_len(tape, c, call.inputs.len())?;
        let coords = args(c).split_off(n_vec);
        vblocks.push(coords.len() as u32);
        point[c] = coords
            .into_iter()
            .map(|s| match s {
                Err(v) => Ok(Coord::Const(v)),
                s => read(s, &call.id).map(|s| Coord::Cell(cell_of(s))),
            })
            .collect::<Result<_, String>>()?;
    }
    let (z, pw) = calls.zp;
    let p = PBlock { inputs: tape.inputs, scalars: pw - tape.inputs, live: 1, points: points.len() as u32 };
    let plan_calls = tape
        .calls
        .iter()
        .enumerate()
        .zip_eq(point)
        .map(|((c, call), point)| {
            let role = calls.roles[c];
            let block = if role == Role::Deferred { Block::Z } else { Block::P };
            let outs = if role == Role::LinearMap { Box::default() } else { (0..call.outs).map(|o| Col::new(block, calls.base[c] + o)).collect() };
            PlanCall { id: call.id.clone(), param: call.param.clone().into(), role, outs, point: point.into() }
        })
        .collect();
    Ok(Plan {
        widths: Widths { aux: tape.marks.len() as u32, ch: place.ch, msg: place.msg, z, p },
        calls: plan_calls,
        owed: owed.into(),
        rows: RowCounts {
            constrained: nodes.committed_products + (tape.checks.len() + place.keyed() + place.nulled() + place.zeros() + points.len()) as u32,
            vrows: nodes.products + nodes.committed_lins,
            ties: nodes.committed_lins,
        },
        points: points.into(),
        cell: cell.into(),
        vblocks: vblocks.into(),
        place,
    })
}

/// **L15: every product and every mark of `tape` is one its roots reach**
/// (`docs/verifier-artifact-format.md` §11), the roles `kinds` gives its
/// calls: what [`plan`]'s one forward pass takes as given, a validating
/// setup's check of `S` (`recursion::cache::admitted`).
///
/// # Errors
///
/// A call with no role, or the first product or mark no root reaches.
pub fn reached(tape: &Tape, kinds: &LeafTable) -> Result<(), String> {
    let (cone, _) = pass::over_z(tape, &pass::Calls::of(tape, kinds)?)?;
    let stray = tape.dag.iter().find(|(id, n)| matches!(n, Node::Mul(..)) && !cone[id.index()]).map(|(id, _)| id);
    match stray.or_else(|| tape.marks.iter().copied().find(|m| !cone[m.index()])) {
        Some(n) => Err(format!("padded wiring (L15): node {} is a product or a mark no root reaches", n.index())),
        None => Ok(()),
    }
}

/// Call `c`'s arguments, element by element, each its [`Source`] by
/// identity (a challenge, a call's output, else a node), or a constant's
/// value.
pub(super) fn args_of(tape: &Tape, c: usize) -> Vec<Result<Source, F128>> {
    let dag = &tape.dag;
    let source = |n: NodeId| match dag.node(n) {
        Node::Const(k) => Err(dag.value(k)),
        Node::Challenge(j) => Ok(Source::Ch(j)),
        Node::Leaf { call, out } => Ok(Source::Out(call, out)),
        _ => Ok(Source::Node(n)),
    };
    let mut out = Vec::with_capacity(tape.calls[c].inputs.len());
    for a in &tape.calls[c].inputs {
        match *a {
            Arg::Node(n) => out.push(source(n)),
            Arg::Span { call, from, to } => out.extend((from..to).map(|o| Ok(Source::Out(call, o)))),
        }
    }
    out
}

/// **Whether `z` satisfies a child's rows as its parent proves them**
/// (`docs/recursion.md` §3.3): `views` and `rest` the child's `V` and `R`
/// over `R`'s columns `shape`, `widths` its `z`'s layout, `n_c` its
/// constrained rows' cube, `end` the row past its own (an application's
/// rows, from there, are not checked). Each constrained row's
/// `(A·z)(B·z) + C·z` vanishes, and each tie's combination of the rows'
/// values: the matrices are read as the SC consumer's prover reads them
/// ([`Views::add_on_conjugates`]).
///
/// # Errors
///
/// A witness not of `widths`, or the first row or tie that does not
/// vanish.
pub fn holds(views: &Views, rest: &Views, shape: &RestShape, widths: &Widths, (n_c, end): (usize, usize), z: &[F128]) -> Result<(), String> {
    if z.len() != widths.len() as usize {
        return Err(format!("padded wiring: witness of {} cells, want {}", z.len(), widths.len()));
    }
    let n = 1usize << views.nu_view;
    let aux_at = widths.offset(Block::Aux) as usize;
    let aux = views.conjugates(&z[aux_at..aux_at + widths.aux as usize]);
    let elems = rest.conjugates(&widths.elements(shape, z, &[], &[F128::ZERO; morps_core::channel::STATE_ELEMS]));
    let [a, b, c] = [0, 1, 2].map(|vi| {
        let mut t = vec![F128::ZERO; end];
        views.add_on_conjugates(&aux, vi * n, &mut t);
        rest.add_on_conjugates(&elems, vi * n, &mut t);
        t
    });
    let value = |r: usize| a[r] * b[r] + c[r];
    if let Some(r) = (0..n_c).find(|&r| !value(r).is_zero()) {
        return Err(format!("padded wiring: constrained row {r} does not vanish"));
    }
    let tie_at = shape.tie_at() as usize;
    let mut ties = vec![F128::ZERO; 1usize << shape.lg_tie];
    for (r, col, coef) in rest.entries().filter(|&(r, _, _)| r >> views.nu_view == 3 && r & (n - 1) < end) {
        ties[(col >> 7) - tie_at] += coef * value(r & (n - 1));
    }
    if let Some(t) = ties.iter().position(|v| !v.is_zero()) {
        return Err(format!("padded wiring: tie {t} does not vanish"));
    }
    Ok(())
}
