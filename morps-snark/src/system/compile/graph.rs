//! The source tape as the compile reads it (`docs/zk-pads.md` §3.4,
//! §4.1): its canonical node graph, what each element read is, the hidden
//! degree of every node and the class of every check.

use morps_core::F128;
use morps_core::artifact::Canonical;
use morps_core::trace::{Event, Node, Tape};

use super::{CompileError, Element, Entry};

/// What a node with no operands is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Leafy {
    /// A hidden atom: [`Entry::V`] for the source tape's `Truth(t)` (`c` its
    /// compact index), or [`Entry::Z`].
    Hidden(Entry),
    /// Any other atom (a constant, an input, a challenge, a leaf output, an
    /// unpadded read, a padded element as sent): public.
    Public,
    /// Not an atom.
    Op,
}

/// The refusal of a kind-6 read past the cap.
pub(super) const OPENING: &str = "a clear element past the cap (an opening's)";

/// A node's value depends on a cap element.
pub(super) const READS_CAP: u8 = 1;

/// The canonical source tape and its classification.
pub(super) struct Graph {
    /// The source tape in canonical form (`docs/zk-pads.md` §4.8): a
    /// node's graph id is its id, everything it depends on before it. The
    /// system's numbering reads this order.
    pub tape: Canonical,
    /// What each element is, in transcript order, a padded one with its
    /// index in the `x` and `m` blocks.
    pub elems: Vec<Element>,
    /// The padded elements' count: the `x` block's and the pads'.
    pub n_x: u32,
    /// The challenges squeezed: the IOP's.
    pub iop_challenges: u32,
    /// Each node's hidden degree, capped at 3.
    pub deg: Vec<u8>,
    /// Each node's [`Leafy`].
    pub leafy: Vec<Leafy>,
    /// Each node's [`READS_CAP`] bit.
    pub reads: Vec<u8>,
}

impl Graph {
    /// Classify `tape`.
    pub fn of(tape: Canonical) -> Result<Self, CompileError> {
        let (elems, n_x, iop_challenges) = elements(&tape)?;
        let mut g = Graph { elems, n_x, iop_challenges, deg: Vec::new(), leafy: Vec::new(), reads: Vec::new(), tape };
        g.classify()?;
        Ok(g)
    }

    /// Node `i`.
    pub fn node(&self, i: u32) -> Node {
        self.tape.dag.node(self.tape.dag.at(i).expect("a node of the graph"))
    }

    /// The operands of node `i`, as graph ids: a product's two, a square's
    /// one, none for a linear node (its terms are [`Self::terms`]) or an atom.
    pub fn operands(&self, i: u32) -> (Option<u32>, Option<u32>) {
        let node = self.node(i);
        if matches!(node, Node::Lin(_)) {
            return (None, None);
        }
        let mut kids = self.tape.dag.operands(node).map(|c| c.index() as u32);
        (kids.next(), kids.next())
    }

    /// The terms of linear node `i`, operands as graph ids, with their
    /// coefficients.
    pub fn terms(&self, i: u32) -> impl DoubleEndedIterator<Item = (u32, F128)> + '_ {
        let Node::Lin(t) = self.node(i) else { panic!("graph: the terms of a node that is not linear") };
        self.tape.dag.terms(t).iter().map(|&(x, c)| (x.index() as u32, self.tape.dag.value(c)))
    }

    /// Degrees, atoms and read bits, in one forward pass.
    fn classify(&mut self) -> Result<(), CompileError> {
        let n = self.tape.dag.len();
        self.deg = vec![0; n];
        self.leafy = vec![Leafy::Op; n];
        self.reads = vec![0; n];
        for i in 0..n as u32 {
            let node = self.node(i);
            let (leafy, reads) = match node {
                Node::Msg(t) => {
                    let e = *self.elems.get(t as usize).ok_or(CompileError::Malformed("a message read past the schedule"))?;
                    match e {
                        Element::Padded(_) => (Leafy::Public, 0),
                        Element::Cap => (Leafy::Public, READS_CAP),
                    }
                }
                // An element's true value, one entry of `u`.
                Node::Truth(t) => match self.elems.get(t as usize) {
                    Some(&Element::Padded(c)) => (Leafy::Hidden(Entry::V(c)), 0),
                    _ => return Err(CompileError::Malformed("the true value of an element no padded read reads")),
                },
                Node::Z(k) => (Leafy::Hidden(Entry::Z(k)), 0),
                Node::Const(_) | Node::Input(_) | Node::Challenge(_) | Node::Leaf { .. } => (Leafy::Public, 0),
                Node::Lin(_) | Node::Mul(..) | Node::Sq(_) | Node::Frob(..) => (Leafy::Op, 0),
            };
            let (a, b) = self.operands(i);
            let (da, db) = (a.map_or(0, |a| self.deg[a as usize]), b.map_or(0, |b| self.deg[b as usize]));
            let (lin_deg, lin_reads) = match node {
                Node::Lin(_) => self.terms(i).fold((0, 0), |(d, r), (x, _)| (d.max(self.deg[x as usize]), r | self.reads[x as usize])),
                _ => (0, 0),
            };
            let i = i as usize;
            self.deg[i] = match (node, leafy) {
                (_, Leafy::Hidden(_)) => 1,
                (Node::Lin(_), _) => lin_deg,
                (Node::Mul(..), _) => (da + db).min(3),
                (Node::Sq(_), _) => (2 * da).min(3),
                // A power of at least four: past every bound once hidden.
                (Node::Frob(..), _) if da > 0 => 3,
                _ => 0,
            };
            self.reads[i] = reads | lin_reads | a.map_or(0, |a| self.reads[a as usize]) | b.map_or(0, |b| self.reads[b as usize]);
            self.leafy[i] = leafy;
        }
        Ok(())
    }
}

/// Classify the elements by their events, the padded ones numbered in
/// order; count them, and the challenges squeezed. The cap and its sample
/// are the kind-6 reads before the first padded one, squeezes among them
/// (`docs/beep-opening.md` §3.2); a kind-6 read after it (an opening's) is
/// refused.
fn elements(tape: &Tape) -> Result<(Vec<Element>, u32, u32), CompileError> {
    let mut elems = Vec::with_capacity(tape.msgs as usize);
    let mut n_x = 0u32;
    let mut squeezed = 0u32;
    let mut leading = true;
    for e in &tape.schedule() {
        match *e {
            Event::ReadClear { arity, .. } => {
                if !leading {
                    return Err(CompileError::Malformed(OPENING));
                }
                elems.extend(std::iter::repeat_n(Element::Cap, arity as usize));
            }
            Event::ReadMsg { arity, .. } => {
                leading = false;
                elems.extend((n_x..n_x + arity as u32).map(Element::Padded));
                n_x += arity as u32;
            }
            Event::Squeeze => {
                squeezed += 1;
            }
        }
    }
    Ok((elems, n_x, squeezed))
}
