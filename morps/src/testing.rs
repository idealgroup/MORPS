//! **For tests only** (`docs/public-api.md` §2.9): the rows' reference
//! evaluator and the selector writer, for an application's tests of its own
//! rows, and forged children and steps, false statements a verifier must
//! refuse. Never a release dependency.

use morps_core::F128;
use morps_snark::recursion::honest::Child;
use morps_snark::recursion::setup::Slot;

use crate::app::{Rows, Step};
use crate::{Error, Mode, Prover, ProverSeed};

pub use morps_snark::recursion::app::fill_selector;

/// Whether transition `t`'s rows, and the header's, hold at `step` over these
/// children's states under the network parameters `params`, one word an
/// element: the reference evaluator a [`Fill`](crate::app::Fill) is held
/// against.
///
/// # Panics
///
/// If the rows read a child past `children`, or a payload past `step`'s.
pub fn holds(rows: &Rows, t: usize, step: &Step, children: &[[u8; 32]], params: &[u64]) -> bool {
    morps_snark::recursion::app::rows_hold(&rows.0, t, step, children, params)
}

/// **An unproved child of a role** ([`Prover::unproved`]): it claims a
/// state and proves nothing.
pub struct Unproved(Child);

/// **What a forged step's slot holds** ([`Prover::forge`]).
pub enum Forged<'a> {
    /// A proof file, reloaded as a real child.
    File(&'a [u8]),
    /// The slot's dummy.
    Empty,
    /// An unproved child.
    Unproved(&'a Unproved),
}

impl<const K: usize, M: Mode> Prover<K, M> {
    /// **An unproved child of this role at `state`**, its validity flag
    /// `flag` ([`ProverSetup::forged_child`]).
    ///
    /// [`ProverSetup::forged_child`]: morps_snark::recursion::setup::ProverSetup::forged_child
    pub fn unproved(&self, state: [u8; 32], flag: bool, seed: ProverSeed) -> Unproved {
        Unproved(self.0.forged_child(seed, state, if flag { F128::ONE } else { F128::ZERO }))
    }

    /// **A proof of `step` over `children`, nothing checked**
    /// ([`ProverSetup::forged_slots`]): the file a verifier must refuse.
    ///
    /// # Errors
    ///
    /// [`Error::Child`] for a file refused or an unproved child of another
    /// role than its slot's group's; [`Error::Step`] for children and a
    /// step the workload does not place.
    ///
    /// [`ProverSetup::forged_slots`]: morps_snark::recursion::setup::ProverSetup::forged_slots
    pub fn forge(&self, children: [Forged<'_>; K], step: &Step, seed: ProverSeed) -> Result<Vec<u8>, Error> {
        let slots = children.map(|c| match c {
            Forged::File(bytes) => Slot::File(bytes),
            Forged::Empty => Slot::Empty,
            Forged::Unproved(u) => Slot::Child(&u.0),
        });
        let proof = self.0.forged_slots(slots, step, seed).map_err(Error::judged)?;
        proof.file().map_err(|e| Error::Step(e.to_string()))
    }
}
