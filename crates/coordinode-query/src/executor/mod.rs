//! Physical query executor: runs logical plans against CoordiNode storage storage.
//!
//! Implements the iterator model for read operations:
//! NodeScan → Traverse → Filter → Project → Aggregate → Sort → Limit/Skip.

pub mod catalog_wait;
pub mod columns;
pub mod constraint_plan;
pub mod eval;
pub mod eval_neutral;
pub mod instant;
pub mod label_kinds;
pub(crate) mod members;
pub mod namespaces;
pub(crate) mod revisions;
pub mod row;
pub mod runner;
pub(crate) mod temporal_read;
pub mod text_searches;

pub use row::Row;
pub use runner::{
    AdaptiveConfig, ExecutionContext, ExecutionError, FeedbackCache, TargetDedup, WriteStats,
    execute, execute_no_commit,
};
