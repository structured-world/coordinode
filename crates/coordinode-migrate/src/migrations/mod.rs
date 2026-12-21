//! The migrations this build ships, one module per release they lead from:
//! a module brings a data directory that release wrote to the shape of the
//! release after it, recognising what it rewrites from the bytes. A build
//! ships a step only when the release before it wrote something this build
//! reads differently; when nothing changed, the list is empty and a
//! directory of the release before opens as it is.

use crate::Migration;

/// The migrations from one release to the next.
pub struct ReleaseStep {
    /// The release whose data directories the step reads.
    pub from: &'static str,
    /// What the step changes, in the order a run applies it.
    pub migrations: &'static [Migration],
}

/// The release steps, oldest first. The release before this build wrote
/// nothing this build reads differently.
pub static RELEASE_STEPS: &[ReleaseStep] = &[];

/// Every migration of every step, in the order a run applies them.
pub fn migrations() -> impl Iterator<Item = &'static Migration> {
    RELEASE_STEPS.iter().flat_map(|step| step.migrations)
}
