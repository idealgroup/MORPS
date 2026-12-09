//! **zk-Ligero's shape, and the geometry record** (`docs/verifier-artifact-format.md`
//! §10.2): the recipe that builds a level's `Pcs` ([`crate::zk::Pcs::build`]) —
//! the opening's numbers, which its tape states, and the commitment's grid,
//! which only a setup reads.

use morps_artifact::artifact::{Artifact, ArtifactError};
use morps_artifact::security::Grind;
use morps_core::cs::Grid;

/// **zk-Ligero's shape** (`docs/verifier-artifact-format.md` §10.2): the one
/// recipe of a `Pcs`. The grid — `P`-rows in a box, the committed prefix,
/// the `L`-rows and the box's columns, which a level's artifact carries in
/// its geometry record for a setup — and the opening's numbers (a level's
/// tape states them, [`morps_artifact::security::OpeningDims::of_set`]).
/// Prover-side: no verifier reads it. It does not name its PCS mode: the
/// artifact's magic does, and [`crate::zk::Pcs::build`] takes it as a type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PcsShape {
    /// The witness's box and the region committed in it; unboxed when
    /// `committed == p_rows`.
    pub grid: Grid,
    /// The codeword's `log₂`.
    pub log_domain: usize,
    /// The query squeezes.
    pub n_queries: usize,
    /// The query phase's and every row-sumcheck round's grind
    /// (`docs/pcs-interface.md` §9); a fold grind of `0` sends no fold nonce.
    pub grind: Grind,
}

impl PcsShape {
    /// **A level's shape, for a setup** (§10.2): its artifact's geometry
    /// record and the opening's numbers its tape states.
    ///
    /// # Errors
    ///
    /// [`morps_artifact::artifact::Rule::Setup`] for a geometry out of range
    /// ([`morps_artifact::artifact::Geometry::grid`]).
    pub fn of_artifact<M: morps_artifact::mode::PadMode>(art: &Artifact<M>) -> Result<Self, ArtifactError> {
        let d = &art.dims;
        Ok(PcsShape { grid: art.geometry.grid()?, log_domain: d.log_domain, n_queries: d.n_queries, grind: Grind::new(d.grind_bits, d.fold_grind_bits) })
    }
}
