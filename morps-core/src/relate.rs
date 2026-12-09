//! **The relations a compiled tape states** (`docs/zk-pads.md` §5.5,
//! `docs/verifier-artifact-format.md` §5): a recording of the system's
//! verifier leaves `K₁`, `K₂` as expressions over the true values
//! `Truth(t)`. Each is linear in its pads, so it is a constant part and one
//! public coefficient a pad. The constant part is the expression with every
//! true value replaced by its sent value `Msg(t)` and the sums folded. The
//! coefficients come from one reverse pass over the cone that carries a pad:
//! an adjoint at each node, multiplied by the public operand at each product,
//! summed at each sum.

use std::collections::BTreeMap;

use crate::error::VerifyError;
use crate::sym::{Affine, Arith, Fixed, PadScale, Ring, Slot};
use crate::trace::{Dag, Node, NodeId, Reading, Recorded, Relation, Trace, Traced};

/// What the pass knows of a node of the cone.
struct Part {
    /// The node with every true value replaced by its sent value, as a value
    /// of the recording.
    value: Traced,
    /// Whether a pad is under it.
    bearing: bool,
}

/// **The relations of the checks recorded so far**: those checks taken off
/// the tape and stated as its relations, constant then coefficients; returned
/// as rows over the slots `Slot::Msg(t)`, for the batch. A pad scale without
/// pads (the clear mode) writes no coefficient, so a term-free relation at no
/// cost in gates (`docs/verifier-artifact-format.md` §5.3).
///
/// # Errors
///
/// A check whose nodes the recording does not hold, or one that is not
/// linear in its pads (a product of two pad-bearing values, a pad squared).
pub fn relate<Rh: PadScale, R: Reading>(dom: &mut Trace<R>) -> Result<Vec<Affine<Fixed<Traced>>>, VerifyError> {
    let checks = dom.drop_checks();
    // By node id: the checks' cones are recorded before the pass.
    let mut parts: Vec<Option<Part>> = (0..dom.read(Dag::len)).map(|_| None).collect();
    let mut rows = Vec::with_capacity(checks.len());
    for &check in &checks {
        constant_parts(dom, check, &mut parts)?;
        let terms = Rh::pad(|| coefficients(dom, check, &parts)).transpose()?.unwrap_or_default();
        let constant = part(&parts, check).value.clone();
        dom.state(Relation { constant: dom.id(&constant), terms: terms.iter().map(|(&t, c)| (t, dom.id(c))).collect() });
        rows.push(Affine::from_parts(Fixed::new(constant), terms.into_iter().map(|(t, c)| (Slot::Msg(t), Fixed::new(c))).collect()));
    }
    Ok(rows)
}

/// The pass's part of a node of a cone it has walked.
fn part(parts: &[Option<Part>], n: NodeId) -> &Part {
    parts[n.index()].as_ref().expect("a node of a walked cone")
}

/// `root`'s cone, each node's constant part recorded through the recording's
/// own arithmetic: a node with no pad under it comes back as itself, by its
/// hash-consing.
fn constant_parts<R: Reading>(dom: &Trace<R>, root: NodeId, parts: &mut [Option<Part>]) -> Result<(), VerifyError> {
    for n in dom.read(|d| d.cone([root], |n| parts[n.index()].is_some())) {
        let at = |c: NodeId| part(parts, c);
        let (value, bearing) = match dom.read(|d| d.node(n)) {
            // The sent value, and the pad at coefficient one.
            Node::Truth(t) => (dom.atom(Recorded::Msg(t)).ok_or_else(|| format!("relate: element {t} is not one the recording read"))?, true),
            Node::Const(c) => (Traced::from_f128(dom.read(|d| d.value(c))), false),
            Node::Lin(t) => {
                let terms = dom.read(|d| d.terms(t).iter().map(|&(x, c)| (x, d.value(c))).collect::<Vec<_>>());
                let value = terms.iter().fold(Traced::zero(), |acc, &(x, c)| acc.add(&Traced::from_f128(c).mul(&at(x).value)));
                (value, terms.iter().any(|&(x, _)| at(x).bearing))
            }
            Node::Mul(a, b) => (at(a).value.mul(&at(b).value), at(a).bearing || at(b).bearing),
            Node::Sq(a) => (at(a).value.square(), at(a).bearing),
            atom => (dom.value_of_atom(n).ok_or_else(|| format!("relate: {atom:?} is not an atom the recording holds"))?, false),
        };
        parts[n.index()] = Some(Part { value, bearing });
    }
    Ok(())
}

/// The coefficient of each pad under `root`, by its element, the adjoints
/// pushed from the root in reverse topological order.
fn coefficients<R: Reading>(dom: &Trace<R>, root: NodeId, parts: &[Option<Part>]) -> Result<BTreeMap<u32, Traced>, VerifyError> {
    let bearing = |n: NodeId| part(parts, n).bearing;
    // Under a node that carries no pad there is nothing to find.
    let order = dom.read(|d| d.cone([root], |n| !bearing(n)));
    let mut adjoint: Vec<Option<Traced>> = vec![None; parts.len()];
    adjoint[root.index()] = Some(Traced::one());
    let add = |adj: &mut [Option<Traced>], n: NodeId, by: Traced| {
        let slot = &mut adj[n.index()];
        *slot = Some(slot.take().map_or_else(|| by.clone(), |a| a.add(&by)));
    };
    let mut terms = BTreeMap::new();
    for &n in order.iter().rev() {
        let Some(alpha) = adjoint[n.index()].take() else { continue };
        match dom.read(|d| d.node(n)) {
            Node::Truth(t) => {
                terms.insert(t, alpha);
            }
            Node::Lin(t) => {
                for (x, c) in dom.read(|d| d.terms(t).iter().map(|&(x, c)| (x, d.value(c))).collect::<Vec<_>>()) {
                    if bearing(x) {
                        add(&mut adjoint, x, alpha.mul(&Traced::from_f128(c)));
                    }
                }
            }
            Node::Mul(a, b) => {
                let (hidden, public) = match (bearing(a), bearing(b)) {
                    (true, false) => (a, b),
                    (false, true) => (b, a),
                    _ => return Err("relate: a product of two pad-bearing values".into()),
                };
                add(&mut adjoint, hidden, alpha.mul(&part(parts, public).value));
            }
            other => return Err(format!("relate: {other:?} is not linear in its pads").into()),
        }
    }
    Ok(terms)
}
