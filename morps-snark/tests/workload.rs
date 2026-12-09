//! **The deployed workload, built once a process** and shared by every
//! file in this binary that runs over it: [`deployed_workload`]'s one
//! real hiding child, keyed with `DEPLOYED_KEY`. A fixture over other
//! inputs — another key, base size or arity — builds its own.

use std::sync::OnceLock;

use morps_snark::recursion::case::DeployedWorkload;
use morps_snark::recursion::fixtures::deployed_workload;

/// [`deployed_workload`], built on first use.
pub fn deployed() -> &'static DeployedWorkload {
    static W: OnceLock<DeployedWorkload> = OnceLock::new();
    W.get_or_init(deployed_workload)
}
