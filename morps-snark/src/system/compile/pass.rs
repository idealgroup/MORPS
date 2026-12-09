//! The compile's reverse pass (`docs/zk-pads.md` §4.1–§4.3): admissible
//! forms, the `λ`-seeded adjoints with the cut at admissible operands, and
//! the terms they leave.

use std::collections::BTreeMap;
use std::rc::Rc;

use morps_core::F128;
use morps_core::trace::Node;

use super::graph::{Graph, Leafy};
use super::program::{Builder, LinComb, Origin, add_scaled};
use super::{CompileError, Entry, Unsupported};

/// A [`super::Form`] as the pass holds it, before `p` is laid out: an
/// [`Entry::Prim`] names a public node by its graph id, renamed to its `p`
/// index at layout ([`super::compile`]). Shared: a node's form is computed
/// once and handed out by reference count.
pub(super) type PForm = Rc<[(Entry, F128)]>;

/// How a node stands to the cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Of hidden degree 0: admissible, its form itself (or its expansion).
    Pub,
    /// A fixed-coefficient linear form over hidden atoms and public entries.
    Adm,
    /// Neither: the pass goes through it.
    Other,
}

/// What the pass leaves.
pub(super) struct Terms {
    /// Product terms: the two operand forms, ordered, and the coefficient.
    pub prod: BTreeMap<(PForm, PForm), LinComb>,
    /// Linear terms: the entry and the coefficient.
    pub lin: BTreeMap<Entry, LinComb>,
    /// The program, holding every coefficient's operations.
    pub builder: Builder,
    /// The program operation of each public node imported, or [`NONE`].
    pub imported: Vec<u32>,
    /// The `λ` weight of each system check, as a program operation.
    pub lambda: Vec<u32>,
}

struct Pass<'g> {
    g: &'g Graph,
    kind: Vec<Kind>,
    forms: Vec<Option<PForm>>,
    /// [`Pass::form`]'s work list (ascending by id) and entries, reused.
    work: Vec<(u32, F128)>,
    out: Vec<(Entry, F128)>,
    t: Terms,
}

/// Run the pass from `checks` (graph ids of the system checks, in check
/// order), each seeded with its `λ` weight.
pub(super) fn run(g: &Graph, checks: &[u32]) -> Result<Terms, CompileError> {
    let n = g.tape.dag.len();
    let mut kind = vec![Kind::Other; n];
    for i in 0..n {
        kind[i] = match (g.node(i as u32), g.leafy[i]) {
            (_, Leafy::Hidden(_)) => Kind::Adm,
            _ if g.deg[i] == 0 => Kind::Pub,
            (Node::Lin(_), _) => {
                if g.terms(i as u32).any(|(x, _)| kind[x as usize] == Kind::Other) {
                    Kind::Other
                } else {
                    Kind::Adm
                }
            }
            _ => Kind::Other,
        };
    }
    let mut p = Pass {
        g,
        kind,
        forms: vec![None; n],
        work: Vec::new(),
        out: Vec::new(),
        t: Terms { prod: BTreeMap::new(), lin: BTreeMap::new(), builder: Builder::default(), imported: vec![NONE; n], lambda: Vec::new() },
    };
    p.t.lambda = lambda_weights(&mut p.t.builder, checks.len(), g.iop_challenges);
    let mut adj: Vec<Option<LinComb>> = vec![None; n];
    for (s, &c) in checks.iter().enumerate() {
        let seed = LinComb::from([(p.t.lambda[s], F128::ONE)]);
        add_to(&mut adj[c as usize], &seed, F128::ONE);
    }
    for i in (0..n).rev() {
        let Some(alpha) = adj[i].take() else { continue };
        if alpha.is_empty() {
            continue;
        }
        p.node(i as u32, &alpha, &mut adj)?;
    }
    Ok(p.t)
}

fn add_to(slot: &mut Option<LinComb>, rhs: &LinComb, c: F128) {
    add_scaled(slot.get_or_insert_with(LinComb::new), rhs, c);
}

impl Pass<'_> {
    /// One node of the pass with adjoint `alpha` (`docs/zk-pads.md` §4.3's table).
    fn node(&mut self, i: u32, alpha: &LinComb, adj: &mut [Option<LinComb>]) -> Result<(), CompileError> {
        if self.kind[i as usize] != Kind::Other {
            for &(e, c) in self.form(i)?.iter() {
                let slot = self.t.lin.entry(e).or_default();
                add_scaled(slot, alpha, c);
            }
            return Ok(());
        }
        let g = self.g;
        let (a, b) = g.operands(i);
        match g.node(i) {
            Node::Lin(_) => {
                for (x, c) in g.terms(i) {
                    add_to(&mut adj[x as usize], alpha, c);
                }
            }
            Node::Mul(..) => {
                let (a, b) = (a.unwrap(), b.unwrap());
                if g.deg[a as usize] == 0 || g.deg[b as usize] == 0 {
                    let (pub_, h) = if g.deg[a as usize] == 0 { (a, b) } else { (b, a) };
                    if self.kind[h as usize] != Kind::Other {
                        self.product(pub_, h, alpha)?;
                    } else {
                        let pi = self.import(pub_)?;
                        let w = self.t.builder.times(alpha, pi);
                        add_to(&mut adj[h as usize], &w, F128::ONE);
                    }
                } else {
                    match (self.kind[a as usize], self.kind[b as usize]) {
                        (Kind::Other, Kind::Other) => self.cross(a, b, alpha)?,
                        (Kind::Other, _) => self.distribute(b, a, alpha)?,
                        (_, Kind::Other) => self.distribute(a, b, alpha)?,
                        _ => self.product(a, b, alpha)?,
                    }
                }
            }
            Node::Sq(_) => {
                let a = a.unwrap();
                if self.kind[a as usize] == Kind::Other {
                    return Err(CompileError::Unsupported(Unsupported::Square));
                }
                self.product(a, a, alpha)?;
            }
            Node::Frob(..) => return Err(CompileError::Unsupported(Unsupported::Square)),
            _ => unreachable!("an atom is admissible"),
        }
        Ok(())
    }

    /// A product term over two admissible nodes' forms.
    fn product(&mut self, a: u32, b: u32, w: &LinComb) -> Result<(), CompileError> {
        let (fa, fb) = (self.form(a)?, self.form(b)?);
        let k = if fa <= fb { (fa, fb) } else { (fb, fa) };
        add_scaled(self.t.prod.entry(k).or_default(), w, F128::ONE);
        Ok(())
    }

    /// `l·h` with `l` admissible and `h` not: `l` times each admissible
    /// part of `h`, the public factors on the way into the coefficient.
    fn distribute(&mut self, l: u32, h: u32, alpha: &LinComb) -> Result<(), CompileError> {
        for (y, w) in self.parts(h, alpha)? {
            self.product(l, y, &w)?;
        }
        Ok(())
    }

    /// `a·b` with neither admissible: each admissible part of `a` times
    /// each of `b`, both parts' public factors in the coefficient.
    fn cross(&mut self, a: u32, b: u32, alpha: &LinComb) -> Result<(), CompileError> {
        for (y, w) in self.parts(a, alpha)? {
            self.distribute(y, b, &w)?;
        }
        Ok(())
    }

    /// A hidden node of degree 1 that is not admissible, as its admissible
    /// parts: walked through sums, products by constants and products by
    /// public values (each one product into the weight), `w` the weight it
    /// is reached with. A shared part reached twice is two parts.
    fn parts(&mut self, h: u32, w: &LinComb) -> Result<Vec<(u32, LinComb)>, CompileError> {
        let g = self.g;
        let mut out = Vec::new();
        let mut stack = vec![(h, w.clone())];
        while let Some((y, w)) = stack.pop() {
            if self.kind[y as usize] != Kind::Other {
                out.push((y, w));
                continue;
            }
            let (a, b) = g.operands(y);
            match g.node(y) {
                Node::Lin(_) => {
                    for (x, c) in g.terms(y) {
                        stack.push((x, w.iter().map(|(&k, &v)| (k, v * c)).collect()));
                    }
                }
                Node::Mul(..) => {
                    let (a, b) = (a.unwrap(), b.unwrap());
                    if g.deg[a as usize] == 0 || g.deg[b as usize] == 0 {
                        let (pub_, hh) = if g.deg[a as usize] == 0 { (a, b) } else { (b, a) };
                        let pi = self.import(pub_)?;
                        let w2 = self.t.builder.times(&w, pi);
                        stack.push((hh, w2));
                    } else {
                        return Err(CompileError::Unsupported(Unsupported::Product));
                    }
                }
                _ => return Err(CompileError::Unsupported(Unsupported::Square)),
            }
        }
        Ok(out)
    }

    /// The form of an admissible node: its expansion through sums and
    /// products by constants, down to entries (`docs/zk-pads.md` §4.1).
    /// Computed once a node, by pushing weights down its cone in
    /// descending id order (operands have lower ids), so a shared operand
    /// gathers every path's weight before it is expanded.
    fn form(&mut self, i: u32) -> Result<PForm, CompileError> {
        if let Some(f) = &self.forms[i as usize] {
            return Ok(f.clone());
        }
        let g = self.g;
        let (mut work, mut out) = (std::mem::take(&mut self.work), std::mem::take(&mut self.out));
        work.push((i, F128::ONE));
        while let Some((j, w)) = work.pop() {
            match (g.leafy[j as usize], g.node(j)) {
                (Leafy::Hidden(h), _) => out.push((h, w)),
                (_, Node::Const(c)) => out.push((Entry::One, w * g.tape.dag.value(c))),
                (Leafy::Public, _) => out.push((Entry::Prim(j), w)),
                (_, Node::Lin(_)) => {
                    for (x, c) in g.terms(j) {
                        match work.binary_search_by_key(&x, |e| e.0) {
                            Ok(k) => work[k].1 += w * c,
                            Err(k) => work.insert(k, (x, w * c)),
                        }
                    }
                }
                (_, Node::Mul(..) | Node::Sq(_) | Node::Frob(..)) if g.deg[j as usize] == 0 => out.push((Entry::Prim(j), w)),
                _ => return Err(CompileError::Malformed("the form of a node that is not admissible")),
            }
        }
        out.sort_unstable_by_key(|e| e.0);
        out.dedup_by(|b, a| {
            a.0 == b.0 && {
                a.1 += b.1;
                true
            }
        });
        let f: PForm = out.iter().filter(|(_, c)| *c != F128::ZERO).copied().collect();
        out.clear();
        (self.work, self.out) = (work, out);
        self.forms[i as usize] = Some(f.clone());
        Ok(f)
    }

    /// The program operation computing public node `i`, its public cone
    /// imported once.
    fn import(&mut self, i: u32) -> Result<u32, CompileError> {
        import(self.g, &mut self.t.builder, &mut self.t.imported, i)
    }
}

/// [`Pass::import`], for a node of `g`; `memo` holds each node's operation,
/// or [`NONE`].
pub(super) fn import(g: &Graph, b: &mut Builder, memo: &mut [u32], root: u32) -> Result<u32, CompileError> {
    let mut stack = vec![(root, false)];
    while let Some((i, expanded)) = stack.pop() {
        if memo[i as usize] != NONE {
            continue;
        }
        let (x, y) = g.operands(i);
        let lin = matches!(g.node(i), Node::Lin(_));
        if !expanded && (x.is_some() || lin) {
            stack.push((i, true));
            if lin {
                stack.extend(g.terms(i).rev().map(|(t, _)| (t, false)));
            }
            stack.extend(y.map(|y| (y, false)));
            stack.extend(x.map(|x| (x, false)));
            continue;
        }
        let o = |k: Option<u32>| memo[k.expect("an operand") as usize];
        let s = Origin::Source;
        let k = match (g.leafy[i as usize], g.node(i)) {
            (Leafy::Hidden(_), _) => return Err(CompileError::Malformed("a hidden atom in a public cone")),
            (_, Node::Const(c)) => b.const_node(g.tape.dag.value(c), s),
            (_, n @ (Node::Input(_) | Node::Challenge(_) | Node::Leaf { .. })) => b.node(n, s),
            (_, Node::Lin(_)) => {
                let terms: Vec<(u32, F128)> = g.terms(i).map(|(t, c)| (memo[t as usize], c)).collect();
                b.lin(&terms, s)
            }
            (_, Node::Mul(..)) => b.mul(o(x), o(y), s),
            (_, Node::Sq(_)) => b.sq(o(x), s),
            // A chain of squares: the program holds each.
            (_, Node::Frob(_, k)) => (0..k).fold(o(x), |a, _| b.sq(a, s)),
            _ => return Err(CompileError::Malformed("a padded element as sent, or an unpadded read, in a system check's public cone")),
        };
        memo[i as usize] = k;
    }
    Ok(memo[root as usize])
}

/// No operation yet: an [`import`] memo's empty entry.
pub(super) const NONE: u32 = u32::MAX;

/// The coordinates of `λ` for `n` system checks, `⌈log₂(n + 1)⌉` (index 0
/// is no check's).
pub(super) fn lambda_bits(n: usize) -> usize {
    (usize::BITS - n.leading_zeros()) as usize
}

/// The `λ` weights of `n` checks as program operations, `λ` the
/// [`lambda_bits`] challenges from `first`: `λ_i = eq(λ, bits(i))` for
/// `i = 1 ..= n`, the eq table built whole (`docs/zk-pads.md` §4.2).
/// Below the last level an entry pair is one product, `t·λ_k` and its sum
/// with `t`; the last level's entries are both products, so each weight is
/// a primitive of `p`.
fn lambda_weights(b: &mut Builder, n: usize, first: u32) -> Vec<u32> {
    let ell = lambda_bits(n);
    let l = Origin::Lambda;
    let one = b.const_node(F128::ONE, l);
    let mut tab = vec![one];
    for k in 0..ell {
        let pow = b.node(Node::Challenge(first + k as u32), l);
        let comp = b.add(one, pow, l);
        let mut next = vec![0u32; 2 * tab.len()];
        let h = tab.len();
        for j in 0..h {
            if k == 0 {
                next[j] = comp;
                next[j + h] = pow;
            } else if k + 1 < ell {
                next[j + h] = b.mul(tab[j], pow, l);
                next[j] = b.add(tab[j], next[j + h], l);
            } else {
                next[j] = b.mul(tab[j], comp, l);
                next[j + h] = b.mul(tab[j], pow, l);
            }
        }
        tab = next;
    }
    (1..=n).map(|i| tab[i]).collect()
}
