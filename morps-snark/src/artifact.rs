//! **A level's artifact, written by the driver**
//! (`docs/verifier-artifact-format.md` §10, §12): its bytes from the PCS the
//! level was proved over, and the audit of an artifact against its statement.

use super::*;
use morps_artifact::artifact::{Artifact, ArtifactError, Geometry, Group, Rule, WalkFacts};
use morps_artifact::family::RoleId;
use morps_pcs::geometry::PcsShape;

/// Emit the artifact of `tape` (the compiled tape, [`crate::record`])
/// for the level `ctx` describes over `pcs`, `roles` the family roles of its
/// groups with an SC consumer in group order (a stand-in group's is
/// `RoleId::NONE`, `docs/family-key.md` §4.3): its bytes and the artifact
/// they write ([`Artifact::emitted`]). A debug build decodes the bytes as a
/// loader does, holds the artifact to them, and checks that the PCS its
/// geometry and its tape build is `pcs`; a release build does not.
///
/// # Errors
///
/// [`Rule::Emit`] if the parent's marks do not settle or `roles` is not one
/// a group with an SC consumer, [`Rule::L10`] as [`Artifact::emitted`].
pub fn emit<M: Draw<Pcs: morps_pcs::mode::Mode>, S: Statement>(
    tape: &Tape,
    pcs: &morps_pcs::zk::Pcs<M::Pcs>,
    ctx: &ProofContext<'_, S>,
    roles: &[RoleId],
) -> Result<(Vec<u8>, Artifact<M>), ArtifactError> {
    let geometry = Geometry::of(&pcs.grid())?;
    let walk = WalkFacts { eval_slot: ctx.shape.level.eval_slot, block_slots: ctx.shape.level.block_slots.clone() };
    let groups = groups_of(&Statement::groups(ctx.statement), roles)?;
    // The parent's committed nodes, settled here, where the artifact is
    // made.
    let canon = morps_core::artifact::Canonical::of(tape);
    let (marks, _) = crate::wiring::padded::marks(&canon, &crate::wiring::padded::linear_maps(&canon), &crate::recursion::leaf_table())
        .map_err(|msg| ArtifactError { rule: Rule::Emit, msg })?;
    let (bytes, art) = Artifact::<M>::emitted(canon.marked(marks), groups, Statement::application(ctx.statement), walk, geometry)?;
    if cfg!(debug_assertions) {
        let back = Artifact::<M>::decode(&bytes).unwrap_or_else(|e| panic!("an emitted artifact decodes: {e}"));
        debug_assert!(
            back.tape == art.tape
                && back.hash == art.hash
                && (&back.groups, back.application, &back.walk, &back.geometry) == (&art.groups, art.application, &art.walk, &art.geometry),
            "the emitted artifact is its bytes'"
        );
        debug_assert!(
            morps_pcs::zk::Pcs::of_artifact(&back).is_ok() && PcsShape::of_artifact(&back).ok().as_ref() == Some(pcs.shape()),
            "the tape and the geometry state the PCS the level was proved with"
        );
    }
    Ok((bytes, art))
}

/// **The level part's groups** of the statement's `shapes`, `roles` given to
/// those with an SC consumer (a capacity) in order and `RoleId::NONE` to the
/// rest.
///
/// # Errors
///
/// [`Rule::Emit`] for another count of roles than of groups with a capacity.
fn groups_of(shapes: &[crate::GroupShape], roles: &[RoleId]) -> Result<Vec<Group>, ArtifactError> {
    let held = shapes.iter().filter(|g| g.capacity > 0).count();
    if held != roles.len() {
        return Err(ArtifactError { rule: Rule::Emit, msg: format!("{} roles for {held} groups with an SC consumer", roles.len()) });
    }
    let mut roles = roles.iter();
    Ok(shapes
        .iter()
        .map(|g| {
            let role = if g.capacity > 0 { *roles.next().expect("counted") } else { RoleId::NONE };
            Group { role, arity: g.arity, mode: g.mode, capacity: g.capacity }
        })
        .collect())
}

/// **Audit the artifact against the level's statement**
/// (`docs/verifier-artifact-format.md` §12): the level's shape derived
/// again from `cfg`, `statement` and its matrices `deferred` over the
/// PCS the artifact builds ([`CompiledShape::derived`]), and its
/// groups (less their roles, the family's) and application the statement's.
///
/// # Errors
///
/// [`Rule::Audit`] if the statement does not shape over the PCS or makes
/// other groups or another application; [`Rule::Setup`] as `Pcs::of_artifact`.
#[cfg(any(test, feature = "testing"))]
pub fn audit<M: Draw<Pcs: morps_pcs::mode::Mode>, S: Statement>(
    art: &Artifact<M>,
    cfg: &ProofConfig,
    statement: &S,
    deferred: &[&dyn morps_sumcheck::matrix::FoldMatrixProver],
) -> Result<(), ArtifactError> {
    let audit = |msg: String| ArtifactError { rule: Rule::Audit, msg };
    let pcs = morps_pcs::zk::Pcs::<M::Pcs>::of_artifact(art)?;
    CompiledShape::derived::<M, _, S>(&pcs, cfg, statement, deferred, morps_core::cs::regions::Regions::for_grid(&pcs.grid()))
        .map(|d| d.shape)
        .map_err(|e| audit(format!("the statement does not shape: {e}")))?;
    let shapes: Vec<crate::GroupShape> = art.groups.iter().map(|g| crate::GroupShape { arity: g.arity, mode: g.mode, capacity: g.capacity }).collect();
    if shapes != Statement::groups(statement) {
        return Err(audit("the statement derives other groups".into()));
    }
    if art.application != Statement::application(statement) {
        return Err(audit("the statement proves another application".into()));
    }
    Ok(())
}
