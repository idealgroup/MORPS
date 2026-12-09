//! **The marks and the pass** (`docs/verifier-artifact-format.md` §4.2):
//! a level's committed nodes, settled where its artifact is produced
//! ([`marks`]), and its padded meaning as its parent's `V` and `R`, read off
//! its node table in one forward pass under those marks ([`views`]).
//!
//! Both read the mark rule's static half ([`over_z`]): which nodes a parent
//! must hold over `z`. [`marks`] counts, for each such node, the products it
//! names through nodes not over `z`, and commits a product left alone in one
//! (a worklist over the products' readers) and a node left with two or more.
//! [`views`] writes each product as a committed cell's row or a virtual
//! row, each committed linear node as a cell and its tie, and refuses an
//! artifact whose marks leave a node over `z` reading a virtual row.

use super::*;
use morps_core::forms::merge_into;
use morps_field::ZipEq;

/// The virtual rows' block code in a [`Key`], past [`Block::ALL`].
const ROW: u64 = 7;

fn row_key(l: u32) -> Key {
    (ROW << 40) | (u64::from(l) << 8)
}

fn is_row(k: Key) -> bool {
    k >> 40 == ROW
}

fn row_of(k: Key) -> u32 {
    ((k >> 8) & 0xFFFF_FFFF) as u32
}

// ------------------------------------------------------------ the rule

/// Each call's role, and its first cell in `Z` or `P`; the `Z` and `P`
/// widths.
pub(super) struct Calls {
    pub(super) roles: Vec<Role>,
    pub(super) base: Vec<u32>,
    pub(super) zp: (u32, u32),
}

impl Calls {
    pub(super) fn of(tape: &Tape, kinds: &LeafTable) -> Result<Self, String> {
        let roles = tape.calls.iter().map(|c| kinds.role(&c.id)).collect::<Result<Vec<_>, _>>()?;
        let (mut z, mut p) = (0u32, tape.inputs);
        let base = tape
            .calls
            .iter()
            .zip_eq(&roles)
            .map(|(c, r)| {
                let w = match r {
                    Role::Deferred => &mut z,
                    Role::Parent | Role::VectorMle => &mut p,
                    Role::LinearMap => return 0,
                };
                std::mem::replace(w, *w + c.outs)
            })
            .collect();
        Ok(Self { roles, base, zp: (z, p) })
    }

    /// A vector-MLE call's vector length: its `param[1]` entries before its
    /// point's `param[0]` coordinates, of `n_ins` inputs.
    pub(super) fn vec_len(tape: &Tape, c: usize, n_ins: usize) -> Result<usize, String> {
        match tape.calls[c].param.as_slice() {
            [l, n] if usize::try_from(n.to_u128()).ok().zip(usize::try_from(l.to_u128()).ok()).is_some_and(|(n, l)| n + l == n_ins) => Ok(n.to_u128() as usize),
            _ => Err(format!("padded wiring: call {c}'s vector and point do not match its param")),
        }
    }

    /// How call `c` reads its arguments (`docs/verifier-artifact-format.md`
    /// §4.2): a vector MLE its point over `z` and its vector linearly, every
    /// other call all of them over `z` — a linear map's too, its outputs
    /// being what products read.
    fn reads(&self, c: usize) -> Reads {
        match self.roles[c] {
            Role::VectorMle => Reads::Point,
            Role::Deferred | Role::Parent | Role::LinearMap => Reads::All,
        }
    }
}

/// Which of a call's arguments are over `z` ([`Calls::reads`]).
enum Reads {
    All,
    Point,
}

/// The nodes the parent's roots reach — relations' constants, checks and
/// call arguments — and **the mark rule's static half**
/// (`docs/verifier-artifact-format.md` §4.2): a node is over `z` when it is
/// an operand of a product or a Frobenius power, a check, or a node argument
/// a call reads over `z` ([`Calls::reads`]).
pub(super) fn over_z(tape: &Tape, calls: &Calls) -> Result<(Vec<bool>, Vec<bool>), String> {
    let dag = &tape.dag;
    let roots = tape.checks.iter().copied().chain(tape.relations.iter().map(|r| r.constant)).chain(tape.call_nodes());
    let mut cone = vec![false; dag.len()];
    roots.for_each(|r| cone[r.index()] = true);
    for (id, node) in dag.iter().collect::<Vec<_>>().into_iter().rev() {
        if cone[id.index()] {
            dag.operands(node).for_each(|x| cone[x.index()] = true);
        }
    }
    let mut z = vec![false; dag.len()];
    for (id, node) in dag.iter().filter(|(id, _)| cone[id.index()]) {
        match node {
            Node::Mul(a, b) => {
                z[a.index()] = true;
                z[b.index()] = true;
            }
            Node::Sq(a) | Node::Frob(a, _) => z[a.index()] = true,
            Node::Lin(_) | Node::Const(_) | Node::Input(_) | Node::Challenge(_) | Node::Msg(_) | Node::Leaf { .. } => {}
            other => return Err(format!("padded wiring: node {} is {other:?}, no public atom of a level's tape", id.index())),
        }
    }
    for c in &tape.checks {
        z[c.index()] = true;
    }
    for (c, call) in tape.calls.iter().enumerate() {
        let point = match calls.reads(c) {
            Reads::All => call.inputs.len(),
            Reads::Point => call.param.first().map_or(0, |l| l.to_u128() as usize),
        };
        let first = call.inputs.len().saturating_sub(point);
        for a in &call.inputs[first..] {
            if let Arg::Node(n) = *a {
                z[n.index()] = true;
            }
        }
    }
    Ok((cone, z))
}

/// The tape's `core.linear_map` calls' matrices, as [`marks`] and [`views`]
/// take them: each the opening's one map ([`morps_artifact::leaf::untwisted_duals`]).
pub fn linear_maps(tape: &Tape) -> Vec<&'static LinearMap> {
    tape.calls.iter().filter(|c| c.id == morps_core::leaf::LINEAR_MAP).map(|_| morps_artifact::leaf::untwisted_duals()).collect()
}

/// Each call's linear map, `maps` the tape's `core.linear_map` calls'
/// matrices in call order, each the one its call names by hash.
fn per_call<'m>(tape: &Tape, calls: &Calls, maps: &[&'m LinearMap]) -> Result<Vec<Option<&'m LinearMap>>, String> {
    let mut linear = maps.iter();
    let mut out = Vec::with_capacity(tape.calls.len());
    for (c, r) in tape.calls.iter().zip_eq(&calls.roles) {
        out.push(if *r == Role::LinearMap {
            let m = *linear.next().ok_or("padded wiring: a core.linear_map call has no map supplied")?;
            if tape.matrix_of(c) != Some(&m.hash()) {
                return Err("padded wiring: a supplied linear map is not the matrix its call names".into());
            }
            Some(m)
        } else {
            None
        });
    }
    if linear.next().is_some() {
        return Err("padded wiring: more linear maps supplied than the tape calls".into());
    }
    Ok(out)
}

// ------------------------------------------------------------ the marks

/// A run of `(product, coefficient)`, ascending by product.
type Run = Vec<(u32, F128)>;

/// Each value's products, named through values not over `z`: the nodes',
/// then the linear maps' outputs', as sorted runs in one arena.
struct Named<'a> {
    tape: &'a Tape,
    calls: &'a Calls,
    maps: &'a [Option<&'a LinearMap>],
    n: usize,
    span: Vec<(u32, u32)>,
    arena: Vec<(u32, F128)>,
    /// Each call's first output's value id, once made.
    outs: Vec<Option<u32>>,
    scratch: (Run, Run),
}

impl Named<'_> {
    /// Value `x`'s run as its reader sees it: none past a node over `z`.
    fn seen(&self, x: usize, z: &[bool]) -> (u32, u32) {
        if x < self.n && z[x] { (0, 0) } else { self.span[x] }
    }

    /// `Σ c_i·run(x_i)` pushed as one run.
    fn sum(&mut self, terms: impl Iterator<Item = (usize, F128)>, z: &[bool]) -> (u32, u32) {
        let (mut acc, mut tmp) = std::mem::take(&mut self.scratch);
        acc.clear();
        for (x, c) in terms {
            let (s, l) = self.seen(x, z);
            tmp.clear();
            merge_into(&mut tmp, &acc, |v| v, &self.arena[s as usize..(s + l) as usize], |v| v * c);
            std::mem::swap(&mut acc, &mut tmp);
        }
        let at = self.arena.len() as u32;
        self.arena.extend_from_slice(&acc);
        self.scratch = (acc, tmp);
        (at, self.arena.len() as u32 - at)
    }

    /// Call `c`'s first output's value id: a linear map's outputs made once,
    /// every other call's naming no product.
    fn outputs(&mut self, c: usize, z: &[bool]) -> Result<u32, String> {
        if let Some(first) = self.outs[c] {
            return Ok(first);
        }
        let n_out = self.tape.calls[c].outs as usize;
        if self.calls.roles[c] != Role::LinearMap {
            let first = self.span.len() as u32;
            self.span.resize(self.span.len() + n_out, (0, 0));
            self.outs[c] = Some(first);
            return Ok(first);
        }
        let ins = values(self.tape, c, &mut |e| self.outputs(e, z))?;
        let m = self.maps[c].ok_or("padded wiring: a linear map call has no map")?;
        if ins.len() != m.n_in() {
            return Err(format!("padded wiring: call {c} gives {} inputs to a map of {}", ins.len(), m.n_in()));
        }
        let rows: Vec<(u32, u32)> = m.rows().iter().map(|row| self.sum(row.iter().zip_eq(&ins).map(|(&mij, &x)| (x, mij)), z)).collect();
        let first = self.span.len() as u32;
        self.span.extend(rows);
        self.outs[c] = Some(first);
        Ok(first)
    }

    /// One forward sweep over the nodes the parent's roots reach.
    fn sweep(&mut self, cone: &[bool], z: &[bool]) -> Result<(), String> {
        let (tape, dag) = (self.tape, &self.tape.dag);
        self.arena.clear();
        self.span.clear();
        self.span.resize(self.n, (0, 0));
        self.outs = vec![None; tape.calls.len()];
        for (id, node) in dag.iter().filter(|(id, _)| cone[id.index()]) {
            let s = match node {
                Node::Mul(..) => {
                    self.arena.push((id.index() as u32, F128::ONE));
                    (self.arena.len() as u32 - 1, 1)
                }
                Node::Lin(t) => self.sum(dag.terms(t).iter().map(|&(x, k)| (x.index(), dag.value(k))), z),
                Node::Leaf { call, out } => {
                    let first = self.outputs(call as usize, z)?;
                    self.span[(first + out) as usize]
                }
                _ => (0, 0),
            };
            self.span[id.index()] = s;
        }
        Ok(())
    }
}

/// Call `c`'s input elements as value ids, a span's its call's outputs'
/// (`outputs` makes them).
fn values(tape: &Tape, c: usize, outputs: &mut dyn FnMut(usize) -> Result<u32, String>) -> Result<Vec<usize>, String> {
    let mut ins = Vec::new();
    for a in &tape.calls[c].inputs {
        match *a {
            Arg::Node(x) => ins.push(x.index()),
            Arg::Span { call: e, from, to } => {
                if e as usize >= c || from > to || to > tape.calls[e as usize].outs {
                    return Err(format!("padded wiring: call {c}'s span {e}.{from}..{to} out of range"));
                }
                let first = outputs(e as usize)? as usize;
                ins.extend(first + from as usize..first + to as usize);
            }
        }
    }
    Ok(ins)
}

/// What settling the marks cost: the nodes over `z` that name a product,
/// the `(node, product)` pairs among them, and the pairs visited.
#[derive(Clone, Copy, Debug, Default)]
pub struct Settled {
    /// Nodes over `z` naming a product.
    pub nodes: usize,
    /// The products they name, counted a node each.
    pub pairs: usize,
    /// Pairs visited by the worklist.
    pub visits: usize,
}

/// **A level's committed nodes**: the products and linear nodes a
/// parent commits a cell for, ascending, under the mark rule
/// (`docs/verifier-artifact-format.md` §4.2) at its least fixed point, and
/// what settling them cost. `tape` is canonical, and the marks are its
/// nodes. A function of the tape and the roles `kinds` gives its calls.
///
/// Each node's products are those it names through nodes not over `z`
/// (one forward sweep, sorted merges); a node over `z` naming one
/// uncommitted product commits it, and the products' readers are told
/// (a worklist, each `(node, product)` pair met a bounded number of times);
/// a node over `z` left naming two or more is committed itself.
///
/// # Errors
///
/// A call with no role, a node a level's tape may not hold, a linear map
/// reading a product, or a node over `z` naming two products that is no
/// linear node.
pub fn marks(tape: &Tape, maps: &[&LinearMap], kinds: &LeafTable) -> Result<(Vec<NodeId>, Settled), String> {
    let calls = Calls::of(tape, kinds)?;
    let maps = per_call(tape, &calls, maps)?;
    let (cone, mut z) = over_z(tape, &calls)?;
    let dag = &tape.dag;
    let n = dag.len();
    let mut named = Named { tape, calls: &calls, maps: &maps, n, span: Vec::new(), arena: Vec::new(), outs: Vec::new(), scratch: (Vec::new(), Vec::new()) };
    named.sweep(&cone, &z)?;
    // A vector entry naming two or more products is over `z` (a rows block
    // holds one product an entry): its readers then see none, swept again.
    let mut entries = false;
    for (c, call) in tape.calls.iter().enumerate().filter(|&(c, _)| calls.roles[c] == Role::VectorMle) {
        let n_vec = Calls::vec_len(tape, c, call.inputs.len())?;
        for a in &call.inputs[..n_vec] {
            if let Arg::Node(x) = *a
                && !z[x.index()]
                && named.span[x.index()].1 > 1
            {
                z[x.index()] = true;
                entries = true;
            }
        }
    }
    if entries {
        named.sweep(&cone, &z)?;
    }
    let Named { span, arena, .. } = named;
    // The worklist: each node over `z` naming a product, its count of
    // uncommitted ones; each product, the nodes naming it.
    let over: Vec<u32> = (0..n as u32).filter(|&i| z[i as usize] && cone[i as usize] && span[i as usize].1 > 0).collect();
    let mut left: Vec<u32> = vec![0; n];
    let mut readers_at = vec![0u32; n + 1];
    for &x in &over {
        let (s, l) = span[x as usize];
        left[x as usize] = l;
        for &(p, _) in &arena[s as usize..(s + l) as usize] {
            readers_at[p as usize + 1] += 1;
        }
    }
    for i in 0..n {
        readers_at[i + 1] += readers_at[i];
    }
    let mut fill = readers_at.clone();
    let mut readers = vec![0u32; readers_at[n] as usize];
    for &x in &over {
        let (s, l) = span[x as usize];
        for &(p, _) in &arena[s as usize..(s + l) as usize] {
            readers[fill[p as usize] as usize] = x;
            fill[p as usize] += 1;
        }
    }
    drop(fill);
    let mut cell = vec![false; n];
    let mut work: Vec<u32> = over.iter().copied().filter(|&x| left[x as usize] == 1).collect();
    let mut cost = Settled { nodes: over.len(), pairs: readers.len(), visits: 0 };
    while let Some(x) = work.pop() {
        if left[x as usize] != 1 {
            continue;
        }
        let (s, l) = span[x as usize];
        let run = &arena[s as usize..(s + l) as usize];
        cost.visits += run.len();
        let Some(&(p, _)) = run.iter().find(|&&(p, _)| !cell[p as usize]) else { continue };
        cell[p as usize] = true;
        for &y in &readers[readers_at[p as usize] as usize..readers_at[p as usize + 1] as usize] {
            cost.visits += 1;
            left[y as usize] -= 1;
            if left[y as usize] == 1 {
                work.push(y);
            }
        }
    }
    let mut out = Vec::new();
    for i in 0..n {
        if cell[i] {
            out.push(dag.at(i as u32).expect("a node of the table"));
        } else if z[i] && cone[i] && left[i] >= 2 {
            if !matches!(dag.node(dag.at(i as u32).expect("a node of the table")), Node::Lin(_)) {
                return Err(format!("padded wiring: node {i} names two products over z and is no linear node"));
            }
            out.push(dag.at(i as u32).expect("a node of the table"));
        }
    }
    Ok((out, cost))
}

/// **Sorted runs summed, scaled**, in `s`'s buffers: every run written
/// scaled (and raised, [`View`]), then adjacent runs merged pairwise until
/// one is left, equal keys combined and a zero sum dropped — `O(N log k)` for
/// `N` terms in `k` runs, no table. The sum is `s.a`.
#[derive(Default)]
struct Sums {
    a: Form,
    b: Form,
    bounds: Vec<usize>,
    next: Vec<usize>,
}

impl Sums {
    fn of<'r>(&mut self, runs: impl Iterator<Item = (&'r [(Key, F128)], u32, F128)>, frobs: &Frobs) -> &[(Key, F128)] {
        self.a.clear();
        self.bounds.clear();
        self.bounds.push(0);
        for (r, pow, c) in runs {
            if r.is_empty() || c.is_zero() {
                continue;
            }
            let from = self.a.len();
            match (pow, c == F128::ONE) {
                (0, true) => self.a.extend_from_slice(r),
                (0, false) => self.a.extend(r.iter().map(|&(k, v)| (k, v * c))),
                _ => raised(&mut self.a, r, pow, c, frobs),
            }
            debug_assert!(self.a[from..].is_sorted_by_key(|t| t.0));
            self.bounds.push(self.a.len());
        }
        while self.bounds.len() > 2 {
            self.b.clear();
            self.next.clear();
            self.next.push(0);
            for w in self.bounds.windows(3).step_by(2) {
                merge_into(&mut self.b, &self.a[w[0]..w[1]], |v| v, &self.a[w[1]..w[2]], |v| v);
                self.next.push(self.b.len());
            }
            if self.bounds.len().is_multiple_of(2) {
                let from = self.bounds[self.bounds.len() - 2];
                self.b.extend_from_slice(&self.a[from..]);
                self.next.push(self.b.len());
            }
            std::mem::swap(&mut self.a, &mut self.b);
            std::mem::swap(&mut self.bounds, &mut self.next);
        }
        &self.a
    }
}

/// **`x ↦ x^(2^k)` by tables** (F₂-linear): for each of the seven binary
/// powers `2^(2^i)`, thirty-two tables of 16, one a nibble of `x`; a power
/// `k` the tables of its bits in turn. 56 KiB, made once a pass.
struct Frobs(Vec<[[F128; 16]; 32]>);

/// `out` extended by run `r` raised to the power `2^pow` (a key's power moves
/// by `pow`, the constant one's does not) and scaled by `c`, sorted again
/// only where a power wrapped past 127 below a lower one of its cell.
fn raised(out: &mut Form, r: &[(Key, F128)], pow: u32, c: F128, frobs: &Frobs) {
    let from = out.len();
    out.extend(r.iter().map(|&(k, v)| {
        let k = if k == morps_core::forms::ONE_KEY { k } else { (k & !0xFF) | (((k & 0xFF) + u64::from(pow)) % 128) };
        (k, frobs.apply(v, pow) * c)
    }));
    if !out[from..].is_sorted_by_key(|t| t.0) {
        out[from..].sort_unstable_by_key(|t| t.0);
    }
}

impl Frobs {
    fn new() -> Self {
        let mut t = vec![[[F128::ZERO; 16]; 32]; 7];
        for (i, tab) in t.iter_mut().enumerate() {
            for (nib, row) in tab.iter_mut().enumerate() {
                let basis: [F128; 4] = std::array::from_fn(|j| F128::from_u128(1u128 << (4 * nib + j)).frobenius(1 << i));
                for v in 1..16usize {
                    let low = v.isolate_lowest_one();
                    row[v] = row[v ^ low] + basis[low.trailing_zeros() as usize];
                }
            }
        }
        Self(t)
    }

    fn apply(&self, x: F128, k: u32) -> F128 {
        if x == F128::ONE || x.is_zero() {
            return x;
        }
        let mut x = x;
        for (i, tab) in self.0.iter().enumerate() {
            if (k >> i) & 1 == 1 {
                let v = x.to_u128();
                x = tab.iter().enumerate().fold(F128::ZERO, |acc, (b, row)| acc + row[((v >> (4 * b)) & 0xF) as usize]);
            }
        }
        x
    }
}

// ------------------------------------------------------------ the pass

/// **A value's form as the pass holds it**: a run of the arena (of its
/// one-term forms, `one`), read at the Frobenius power `2^pow` — a
/// Frobenius power is its operand's run read higher, written out only by
/// what reads it.
#[derive(Clone, Copy, Default)]
struct View {
    at: u32,
    len: u32,
    pow: u8,
    one: bool,
}

/// **The forms**: the runs of two or more terms, and the one-term forms.
#[derive(Default)]
struct Arena {
    terms: Form,
    ones: Form,
}

impl Arena {
    fn of(&self, v: View) -> &[(Key, F128)] {
        let t = if v.one { &self.ones } else { &self.terms };
        &t[v.at as usize..(v.at + v.len) as usize]
    }
}

/// The pass's state: every value's form, over `z` and the virtual rows; the
/// rows written so far.
struct Pass<'t> {
    tape: &'t Tape,
    calls: Calls,
    place: &'t Placement,
    maps: Vec<Option<&'t LinearMap>>,
    /// Each value's form ([`View`]): the nodes', then each call's outputs'
    /// from its [`Self::off`], made at their first read.
    span: Vec<View>,
    arena: Arena,
    off: Vec<u32>,
    made: Vec<bool>,
    /// Each linear map's argument values, once read.
    args: Vec<Option<Vec<usize>>>,
    sums: Sums,
    /// The Frobenius's byte tables.
    frobs: Frobs,
    /// A raised run, written out for a row.
    scratch: Form,
    /// The product cells' operands, in cell order, and each one's `Aux` cell.
    pa: Rows,
    pb: Rows,
    prod_cell: Vec<u32>,
    /// The virtual rows' operands.
    va: Rows,
    vb: Rows,
    /// The ties' entries, `(virtual row, tie, coefficient)`.
    tie_at: Vec<(u32, u32, F128)>,
    /// `Aux` cells and ties so far.
    n_cells: u32,
    n_ties: u32,
}

/// **Rows of forms, flat**: row `i` is `terms[ends[i − 1]..ends[i]]`, its
/// terms sorted by key.
#[derive(Default)]
struct Rows {
    ends: Vec<u32>,
    terms: Form,
}

impl Rows {
    fn push(&mut self, f: impl IntoIterator<Item = (Key, F128)>) {
        self.terms.extend(f);
        self.ends.push(self.terms.len() as u32);
    }

    fn len(&self) -> usize {
        self.ends.len()
    }

    fn row(&self, i: usize) -> &[(Key, F128)] {
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.terms[start..self.ends[i] as usize]
    }
}

impl Pass<'_> {
    /// Value `v`'s form, over `z` alone, pushed as a row of `out`; a
    /// virtual row in it is a wrong mark.
    fn z_into(&mut self, v: usize, what: &str, out: &mut Rows) -> Result<(), String> {
        self.over_z(v, what)?;
        let view = self.span[v];
        if view.pow == 0 {
            out.push(self.arena.of(view).iter().copied());
        } else {
            self.scratch.clear();
            raised(&mut self.scratch, self.arena.of(view), u32::from(view.pow), F128::ONE, &self.frobs);
            out.push(self.scratch.iter().copied());
        }
        Ok(())
    }

    /// Value `v` is over `z` alone; a virtual row in it is a wrong mark.
    fn over_z(&self, v: usize, what: &str) -> Result<(), String> {
        if self.run(v).iter().any(|t| is_row(t.0)) {
            return Err(format!("padded wiring: {what} reads a product no cell holds: the artifact's marks are wrong"));
        }
        Ok(())
    }

    /// Value `v`'s run, before its power.
    fn run(&self, v: usize) -> &[(Key, F128)] {
        self.arena.of(self.span[v])
    }

    /// Value `v`'s form, its power applied.
    fn form(&mut self, v: usize) -> Form {
        let pow = self.span[v].pow;
        if pow == 0 {
            return self.run(v).to_vec();
        }
        let mut out = Form::new();
        raised(&mut out, self.arena.of(self.span[v]), u32::from(pow), F128::ONE, &self.frobs);
        out
    }

    /// Value `v`'s form `f`, made: one term among the kept, more a run.
    fn push(&mut self, v: usize, f: &[(Key, F128)]) {
        let (t, one) = if f.len() <= 1 { (&mut self.arena.ones, true) } else { (&mut self.arena.terms, false) };
        let at = t.len() as u32;
        t.extend_from_slice(f);
        self.span[v] = View { at, len: f.len() as u32, pow: 0, one };
        self.made[v] = true;
    }

    /// Output `o` of call `c`, made at its first read: a cell for a deferred
    /// call and a parent scalar, its map's row over its arguments for a
    /// linear map.
    fn output(&mut self, c: usize, o: usize) -> Result<usize, String> {
        let v = self.off[c] as usize + o;
        if self.made[v] {
            return Ok(v);
        }
        match self.calls.roles[c] {
            Role::Deferred | Role::Parent | Role::VectorMle => {
                let b = if self.calls.roles[c] == Role::Deferred { Block::Z } else { Block::P };
                self.push(v, &[(key(Col::new(b, self.calls.base[c] + o as u32), 0), F128::ONE)]);
            }
            Role::LinearMap => {
                if self.args[c].is_none() {
                    let ins = self.inputs(c)?;
                    let m = self.maps[c].ok_or("padded wiring: a linear map call has no map")?;
                    if ins.len() != m.n_in() {
                        return Err(format!("padded wiring: call {c} gives {} inputs to a map of {}", ins.len(), m.n_in()));
                    }
                    self.args[c] = Some(ins);
                }
                let (m, ins) = (self.maps[c].ok_or("padded wiring: a linear map call has no map")?, self.args[c].as_deref().unwrap_or_default());
                let (span, arena) = (&self.span, &self.arena);
                self.sums.of(m.rows()[o].iter().zip_eq(ins).map(|(&mij, &x)| (arena.of(span[x]), u32::from(span[x].pow), mij)), &self.frobs);
                let f = std::mem::take(&mut self.sums.a);
                self.push(v, &f);
                self.sums.a = f;
            }
        }
        Ok(v)
    }

    /// A call's input elements as value ids, spans expanded.
    fn inputs(&mut self, c: usize) -> Result<Vec<usize>, String> {
        let mut ins = Vec::new();
        for a in self.tape.calls[c].inputs.clone() {
            match a {
                Arg::Node(n) => ins.push(n.index()),
                Arg::Span { call: e, from, to } => {
                    if e as usize >= c || from > to || to > self.tape.calls[e as usize].outs {
                        return Err(format!("padded wiring: call {c}'s span {e}.{from}..{to} out of range"));
                    }
                    for o in from..to {
                        ins.push(self.output(e as usize, o as usize)?);
                    }
                }
            }
        }
        Ok(ins)
    }

    /// The node table, forward: each value's form, each product's row, each
    /// committed node's cell.
    fn nodes(&mut self, cone: &[bool]) -> Result<(), String> {
        let tape = self.tape;
        let dag = &tape.dag;
        let mut marks = tape.marks.iter().peekable();
        for (id, node) in dag.iter() {
            let i = id.index();
            let marked = marks.next_if(|&&m| m == id).is_some();
            if !cone[i] {
                if marked {
                    return Err(format!("padded wiring: node {i} is committed and nothing reads it"));
                }
                continue;
            }
            let atom = |b: Block, at: Option<&u32>, what: &str| {
                at.map(|&c| (key(Col::new(b, c), 0), F128::ONE)).ok_or_else(|| format!("padded wiring: {what} out of range"))
            };
            match node {
                Node::Const(c) => {
                    let v = dag.value(c);
                    let f: &[(Key, F128)] = if v.is_zero() { &[] } else { &[(morps_core::forms::ONE_KEY, v)] };
                    self.push(i, f);
                }
                Node::Input(k) if k < tape.inputs => self.push(i, &[(key(Col::new(Block::P, k), 0), F128::ONE)]),
                Node::Challenge(j) => {
                    let t = atom(Block::Ch, self.place.ch_at.get(j as usize), "a challenge")?;
                    self.push(i, &[t]);
                }
                Node::Msg(m) => {
                    let t = atom(Block::Msg, self.place.msg_at.get(m as usize), "a message")?;
                    self.push(i, &[t]);
                }
                Node::Leaf { call, out } => {
                    if out >= tape.calls[call as usize].outs {
                        return Err(format!("padded wiring: leaf output {call}.{out} out of range"));
                    }
                    let v = self.output(call as usize, out as usize)?;
                    self.span[i] = self.span[v];
                    self.made[i] = true;
                }
                Node::Mul(a, b) => {
                    let l = self.va.len() as u32;
                    let (mut x, mut y) = if marked {
                        (std::mem::take(&mut self.pa), std::mem::take(&mut self.pb))
                    } else {
                        (std::mem::take(&mut self.va), std::mem::take(&mut self.vb))
                    };
                    self.z_into(a.index(), "a product's operand", &mut x)?;
                    self.z_into(b.index(), "a product's operand", &mut y)?;
                    if marked {
                        (self.pa, self.pb) = (x, y);
                        self.prod_cell.push(self.n_cells);
                        self.push(i, &[(key(Col::new(Block::Aux, self.n_cells), 0), F128::ONE)]);
                        self.n_cells += 1;
                    } else {
                        (self.va, self.vb) = (x, y);
                        self.push(i, &[(row_key(l), F128::ONE)]);
                    }
                }
                Node::Sq(a) | Node::Frob(a, _) => {
                    let k = if let Node::Frob(_, k) = node { k } else { 1 };
                    if self.run(a.index()).iter().any(|t| is_row(t.0)) {
                        return Err("padded wiring: a Frobenius power reads a product no cell holds: the artifact's marks are wrong".into());
                    }
                    // Its operand's run at a power more: written by its readers.
                    let v = self.span[a.index()];
                    self.span[i] = View { pow: ((u32::from(v.pow) + k) % 128) as u8, ..v };
                    self.made[i] = true;
                }
                Node::Lin(t) => {
                    let (span, arena) = (&self.span, &self.arena);
                    self.sums.of(dag.terms(t).iter().map(|&(x, k)| (arena.of(span[x.index()]), u32::from(span[x.index()].pow), dag.value(k))), &self.frobs);
                    let f = std::mem::take(&mut self.sums.a);
                    if marked {
                        self.tie(i, &f);
                    } else {
                        self.push(i, &f);
                    }
                    self.sums.a = f;
                }
                other => return Err(format!("padded wiring: {other:?} is no public atom of a level's tape")),
            }
            if marked && !matches!(node, Node::Mul(..) | Node::Lin(_)) {
                return Err(format!("padded wiring: node {i} is committed and is no product or linear node"));
            }
        }
        if marks.next().is_some() {
            return Err("padded wiring: a mark names no node of the tape".into());
        }
        Ok(())
    }

    /// Committed linear node `i` of form `f`: its cell, its tie's row
    /// `cell + lin` and its tie; `i`'s form the cell.
    fn tie(&mut self, i: usize, f: &[(Key, F128)]) {
        let own = key(Col::new(Block::Aux, self.n_cells), 0);
        let (l, t) = (self.va.len() as u32, self.n_ties);
        let mut lin: Form = f.iter().copied().filter(|t| !is_row(t.0)).collect();
        morps_core::forms::add_term(&mut lin, (own, F128::ONE));
        self.va.push(lin);
        self.vb.push([(morps_core::forms::ONE_KEY, F128::ONE)]);
        self.tie_at.extend(f.iter().filter(|x| is_row(x.0)).map(|x| (row_of(x.0), t, x.1)).chain([(l, t, F128::ONE)]));
        (self.n_cells, self.n_ties) = (self.n_cells + 1, self.n_ties + 1);
        self.push(i, &[(own, F128::ONE)]);
    }
}

/// The pass over `tape`'s nodes ([`Pass::nodes`]).
fn passed<'t>(tape: &'t Tape, maps: &[&'t LinearMap], kinds: &LeafTable, place: &'t Placement) -> Result<Pass<'t>, String> {
    let calls = Calls::of(tape, kinds)?;
    let (cone, _) = over_z(tape, &calls)?;
    let per_call = per_call(tape, &calls, maps)?;
    let n_marks = tape.marks.len();
    // Each call's first output's value id, past the nodes.
    let mut off = Vec::with_capacity(tape.calls.len());
    let mut values = tape.dag.len() as u32;
    for c in &tape.calls {
        off.push(values);
        values = values.checked_add(c.outs).ok_or("padded wiring: the calls' outputs overflow")?;
    }
    let values = values as usize;
    let mut p = Pass {
        tape,
        place,
        maps: per_call,
        span: vec![View::default(); values],
        arena: Arena::default(),
        off,
        made: vec![false; values],
        args: vec![None; tape.calls.len()],
        sums: Sums::default(),
        frobs: Frobs::new(),
        scratch: Form::new(),
        pa: Rows::default(),
        pb: Rows::default(),
        prod_cell: Vec::with_capacity(n_marks),
        va: Rows::default(),
        vb: Rows::default(),
        tie_at: Vec::new(),
        n_cells: 0,
        n_ties: 0,
        calls,
    };
    p.nodes(&cone)?;
    Ok(p)
}

/// **`V` and `R`, written by one pass over `tape`'s nodes** (`docs/recursion.md`
/// §3.5): the stacked views `A`, `B`, `C` and the ties' `M`, each
/// view's rows in final order — the product cells (`C` their own cell), the
/// checks and the key's ties (`B` the validity flag), the dummy's state and
/// the flag (`B` one plus it), the
/// placement's zero rows and one a point cell of `plan`, empty rows to the
/// constrained cube, the virtual rows, then each vector MLE's entries at
/// its block's aligned base — `V` their `Aux` terms over `(power, cell)`,
/// `R` the rest over `R`'s columns `rest` (a term's element and power), and
/// `app`'s rows in bit form past the child verifier's. `place` and `plan`
/// are `tape`'s. What the SC file holds and a key's check rebuilds.
///
/// # Errors
///
/// As [`marks`]' refusals of a wrong mark: a node read over `z` that reads a
/// product no cell holds, a vector entry naming two; a call with no role,
/// a linear map that is not its call's; a term with a Frobenius power on a
/// field block, or a cell past `rest`'s blocks.
pub fn views<'t>(tape: &'t Tape, maps: &[&'t LinearMap], kinds: &LeafTable, plan: &'t Plan, rest: &RestShape, app: &AppRows) -> Result<[Views; 2], String> {
    let mut p = passed(tape, maps, kinds, &plan.place)?;
    let mut gated = Rows::default();
    for c in &tape.checks {
        p.z_into(c.index(), "a check", &mut gated)?;
    }
    // The key's and the parameters' ties are gated as the checks are: a
    // dummy absorbs neither.
    for r in p.place.key_rows() {
        gated.push(r);
    }
    // Every call's arguments over `z`; a vector MLE's entries, one product
    // each, its rows block.
    let mut blocks: Vec<[Rows; 3]> = Vec::new();
    let mut scratch = Rows::default();
    for c in 0..tape.calls.len() {
        let role = p.calls.roles[c];
        if role == Role::LinearMap {
            continue;
        }
        let mut ins = p.inputs(c)?;
        if role == Role::VectorMle {
            let point = ins.split_off(Calls::vec_len(tape, c, ins.len())?);
            let mut b: [Rows; 3] = Default::default();
            for v in std::mem::replace(&mut ins, point) {
                let f = p.form(v);
                let mut rows = f.iter().filter(|t| is_row(t.0));
                match (rows.next(), rows.next()) {
                    (None, _) => {
                        b[0].push(std::iter::empty());
                        b[1].push(std::iter::empty());
                    }
                    (Some(&(l, coef)), None) => {
                        b[0].push(p.va.row(row_of(l) as usize).iter().map(|&(k, x)| (k, x * coef)));
                        b[1].push(p.vb.row(row_of(l) as usize).iter().copied());
                    }
                    _ => return Err(format!("padded wiring: an entry of call {c}'s vector reads two products no cell holds: the artifact's marks are wrong")),
                }
                b[2].push(f.into_iter().filter(|t| !is_row(t.0)));
            }
            blocks.push(b);
        }
        for v in ins {
            p.over_z(v, "a call's argument")?;
        }
    }
    // The zero rows: the placement's, then each point cell's copy.
    let w = &plan.widths;
    let one = morps_core::forms::ONE_KEY;
    let mut zeros = Rows::default();
    for r in p.place.zero_rows() {
        zeros.push(r.into_iter().filter(|t| !t.1.is_zero()));
    }
    let mut copies: Vec<Form> = Vec::new();
    for (j, s) in plan.points.iter().enumerate() {
        let mut f: Form = match *s {
            Source::Ch(k) => {
                vec![(key(Col::new(Block::Ch, *p.place.ch_at.get(k as usize).ok_or("padded wiring: a point's challenge out of range")?), 0), F128::ONE)]
            }
            Source::Node(n) => {
                p.z_into(n.index(), "a point", &mut scratch)?;
                scratch.row(scratch.len() - 1).to_vec()
            }
            Source::Out(c, o) => {
                let v = p.output(c as usize, o as usize)?;
                p.z_into(v, "a point", &mut scratch)?;
                scratch.row(scratch.len() - 1).to_vec()
            }
        };
        if cfg!(debug_assertions) {
            copies.push(f.clone());
        }
        morps_core::forms::add_term(&mut f, (key(Col::new(Block::P, w.p.point(j as u32)), 0), F128::ONE));
        zeros.push(f);
    }
    debug_assert!(
        {
            copies.sort();
            copies.windows(2).all(|x| x[0] != x[1])
        },
        "padded wiring: two point cells copy one row"
    );
    let flag = key(Col::new(Block::P, w.p.flag()), 0);
    // `B` one plus the flag on the state's cells and on the flag itself.
    let nulled: Vec<[(Key, F128); 1]> = (0..p.place.nulled())
        .map(|i| [(if i < morps_core::channel::STATE_ELEMS { key(Col::new(Block::P, w.p.public() + i as u32), 0) } else { flag }, F128::ONE)])
        .collect();
    let (n_c, (bases, end)) = (plan.rows.constrained_cube(), plan.vblock_bases());
    let nu_view = plan.nu_view_with(app);
    let (nu_aux, nu_elems) = (log2_ceil(w.aux as usize), rest.nu_elems());
    let (n_p, n_g, n_n, n_z, n_v) = (p.pa.len(), gated.len(), nulled.len(), zeros.len(), p.va.len());
    let unit_c: Vec<[(Key, F128); 1]> = p.prod_cell.iter().map(|&c| [(key(Col::new(Block::Aux, c), 0), F128::ONE)]).collect();
    // Row `i` of view `vi`'s terms.
    let row = |vi: usize, i: usize| -> &[(Key, F128)] {
        let (g, n, z) = (n_p + n_g, n_p + n_g + n_n, n_p + n_g + n_n + n_z);
        if i < n_p {
            [p.pa.row(i), p.pb.row(i), &unit_c[i][..]][vi]
        } else if i < g {
            if vi == 0 { gated.row(i - n_p) } else { &[] }
        } else if i < n {
            if vi == 0 { &nulled[i - g][..] } else { &[] }
        } else if i < z {
            if vi == 0 { zeros.row(i - n) } else { &[] }
        } else if i < n_c {
            &[]
        } else if i - n_c < n_v {
            [p.va.row(i - n_c), p.vb.row(i - n_c), &[]][vi]
        } else {
            blocks.iter().zip_eq(&bases).find_map(|(b, &base)| i.checked_sub(base as usize).filter(|&e| e < b[0].len()).map(|e| b[vi].row(e))).unwrap_or(&[])
        }
    };
    let (mut vb, mut rb) = (morps_sumcheck::matrix::RowsBuilder::with_capacity(0), morps_sumcheck::matrix::RowsBuilder::with_capacity(0));
    let (mut rrow, mut aux) = (Vec::<(u32, F128)>::new(), Vec::<(u32, F128)>::new());
    let r_col = |k: Key| -> Result<u32, String> {
        let (col, frob) = unkey(k);
        let elem = match col.block() {
            Block::Msg => rest.msg(col.index())?,
            Block::Ch => rest.ch(col.index())?,
            _ if frob != 0 => return Err(format!("padded wiring: a term of {col:?} names a Frobenius power; the field blocks have none")),
            _ => match w.field_cell(col) {
                FieldCell::Committed(c) => rest.field(c)?,
                FieldCell::Public(c) => rest.public(c)?,
            },
        };
        Ok((elem << 7) | frob as u32)
    };
    let flag_one = [(one, F128::ONE), (flag, F128::ONE)];
    let flag_only = [(flag, F128::ONE)];
    let one_only = [(one, F128::ONE)];
    for vi in 0..3 {
        for i in 0..1usize << nu_view {
            // The `B` of the gated, nulled and zero rows.
            let terms: &[(Key, F128)] = match (vi, i.checked_sub(n_p)) {
                (1, Some(j)) if j < n_g => &flag_only,
                (1, Some(j)) if j < n_g + n_n => &flag_one,
                (1, Some(j)) if j < n_g + n_n + n_z => &one_only,
                _ => row(vi, i),
            };
            rrow.clear();
            aux.clear();
            for &(k, c) in terms {
                let (col, frob) = unkey(k);
                if col.block() == Block::Aux {
                    aux.push(((col.index() << 7) | frob as u32, c));
                } else {
                    rrow.push((r_col(k)?, c));
                }
            }
            if aux.iter().any(|&(c, _)| (c >> 7) as usize >= 1usize << nu_aux) || rrow.iter().any(|&(c, _)| (c >> 7) as usize >= 1usize << nu_elems) {
                return Err("padded wiring: a column is past its matrix's cells".into());
            }
            aux.sort_unstable_by_key(|e| e.0);
            rrow.sort_unstable_by_key(|e| e.0);
            vb.push_row(aux.iter().copied());
            rb.push_row(rrow.iter().copied());
        }
    }
    // The ties' view: `R`'s alone, each tie at its element.
    p.tie_at.sort_unstable_by_key(|e| (e.0, e.1));
    let mut at = p.tie_at.iter().peekable();
    for i in 0..1usize << nu_view {
        vb.push_row(std::iter::empty());
        rrow.clear();
        while let Some(&(_, t, c)) = at.next_if(|e| n_c + e.0 as usize == i) {
            rrow.push((rest.tie(t)? << 7, c));
        }
        if rrow.iter().any(|&(c, _)| (c >> 7) as usize >= 1usize << nu_elems) {
            return Err("padded wiring: a column is past its matrix's cells".into());
        }
        rb.push_row(rrow.iter().copied());
    }
    let v = Views::assemble(nu_view, nu_aux, vb.finish(2 + nu_view, 7 + nu_aux));
    let r = Views::assemble(nu_view, nu_elems, rb.finish(2 + nu_view, 7 + nu_elems));
    if app.shape.is_none() {
        return Ok([v, r]);
    }
    let base = app.base(end);
    let raw =
        app.entries.iter().map(|e| Ok((((e.view as u32) << nu_view) | (base + e.row), rest.atom_col(e.atom)?, e.coef))).collect::<Result<Vec<_>, String>>()?;
    Ok([v, r.with_raw_folded(raw)?])
}
