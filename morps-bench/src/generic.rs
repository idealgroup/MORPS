//! **The workloads without an application**: `S` (padded, arity 1), `S₂`
//! (padded, arity 2) and `{A, P}` (`A` clear of arity 2 over `(A, 1)`,
//! `(P, 1)`; `P` padded of arity 1 over `(A, 1)`), each at the deployed
//! search, a first proof over empty slots and a step over real children.

use morps::app::Step;
use morps::{Clear, Family, Group, Pads, Params, RoleId, Search};

use crate::{Case, Plan, Role, Workload};

/// The label every workload here runs under.
const LABEL: &[u8] = b"morps-bench";
/// A one-role family's role, and `{A, P}`'s `A`.
const R0: RoleId = RoleId(0);
/// `{A, P}`'s `P`.
const R1: RoleId = RoleId(1);

/// The workloads, by name.
pub const WORKLOADS: [Workload; 3] = [
    Workload { name: "s", about: "S: padded, arity 1, no application", plan: s },
    Workload { name: "s2", about: "S2: padded, arity 2, no application", plan: s2 },
    Workload { name: "ap", about: "{A, P}: A clear of arity 2 over (A, P), P padded of arity 1 over A, no application", plan: ap },
];

/// A case of no payload at the state of every byte `n`.
fn case(name: &str, role: usize, n: u8, children: &[Option<usize>]) -> Case {
    Case { name: name.into(), role, step: Step { state: [n; 32], payloads: Vec::new() }, children: children.to_vec(), timed: true }
}

/// The plan of `family` and `roles` over `cases`, of no network parameter.
fn plan(family: fn() -> Family, roles: Vec<Role>, cases: Vec<Case>) -> Plan {
    Plan { label: LABEL.to_vec(), params: Params::default(), family: Box::new(family), roles, cases }
}

/// `S`: a first proof, then a step over it.
fn s() -> Plan {
    let family = || Family::new(LABEL).role::<1, Pads>(&[Group { role: R0, arity: 1 }], None, Search::deployed()).expect("S");
    plan(family, vec![Role::new::<1, Pads>(R0, "S")], vec![case("first", 0, 0, &[None]), case("step", 0, 1, &[Some(0)])])
}

/// `S₂`: a first proof, then a step over two of it.
fn s2() -> Plan {
    let family = || Family::new(LABEL).role::<2, Pads>(&[Group { role: R0, arity: 2 }], None, Search::deployed()).expect("S2");
    plan(family, vec![Role::new::<2, Pads>(R0, "S2")], vec![case("first", 0, 0, &[None, None]), case("step", 0, 1, &[Some(0), Some(0)])])
}

/// `{A, P}`: a first `A`, a `P` over it, an `A` over both, a `P` over that.
fn ap() -> Plan {
    let family = || {
        let (a, p) = (Group { role: R0, arity: 1 }, Group { role: R1, arity: 1 });
        let f = Family::new(LABEL).role::<2, Clear>(&[a, p], None, Search::deployed()).expect("A");
        f.role::<1, Pads>(&[a], None, Search::deployed()).expect("P")
    };
    let cases = vec![
        case("A first", 0, 0, &[None, None]),
        case("P first", 1, 1, &[Some(0)]),
        case("A step", 0, 2, &[Some(0), Some(1)]),
        case("P step", 1, 3, &[Some(2)]),
    ];
    plan(family, vec![Role::new::<2, Clear>(R0, "A"), Role::new::<1, Pads>(R1, "P")], cases)
}
