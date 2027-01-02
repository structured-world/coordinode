//! Physical query executor: runs logical plans against CoordiNode storage storage.
//!
//! Implements the iterator model for read operations:
//! NodeScan → Traverse → Filter → Project → Aggregate → Sort → Limit/Skip.

pub(crate) mod body_reads;
pub mod catalog_wait;
pub mod columns;
pub mod constraint_plan;
pub(crate) mod definitions;
pub mod eval;
pub mod eval_neutral;
pub(crate) mod evaluated;
pub mod instant;
pub(crate) mod kinds;
pub mod label_kinds;
mod listing;
pub(crate) mod members;
pub mod namespaces;
pub(crate) mod patterns;
pub(crate) mod revisions;
pub mod row;
pub mod runner;
pub(crate) mod temporal_read;
pub(crate) mod text_functions;
pub mod text_searches;

pub use definitions::StatementDefinitions;
pub use row::Row;
pub use runner::{
    AdaptiveConfig, ExecutionContext, ExecutionError, FeedbackCache, TargetDedup, WriteStats,
    execute, execute_no_commit,
};
