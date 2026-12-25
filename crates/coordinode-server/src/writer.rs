//! [`ReplicatedWriter`]: the server-facing Cypher write coordination point.

use std::collections::HashMap;
use std::sync::Arc;

use coordinode_core::graph::types::Value;
use coordinode_embed::db::{AdmittedRun, CypherResult, FirstStep, StatementOptions, StatementRest};
use coordinode_embed::{Database, DatabaseError, StatementCalls};
use coordinode_query::advisor::source::SourceContext;
use parking_lot::RwLock;

/// Routes Cypher execution into the replicated write path and surfaces the
/// committed Raft index of any write.
///
/// The actual materialisation of a write (resolving `NOW()`, `RAND()`,
/// trigger results) happens inside the executor during query execution; the
/// deterministic write-set is then proposed through the [`Database`]'s
/// injected proposal pipeline. This writer is the seam the gRPC layer calls
/// so that:
///
/// 1. write coordination lives above the engine and below the server, and
/// 2. [`CypherResult::write_stats`]`.applied_index` carries the committed
///    index of *this* write — the faithful causal `operationTime` token —
///    instead of the caller having to sample the node's current applied
///    index (which is not this write's index; the operationTime inaccuracy).
pub(crate) struct ReplicatedWriter {
    database: Arc<RwLock<Database>>,
}

impl ReplicatedWriter {
    /// Wrap the shared database handle.
    pub(crate) fn new(database: Arc<RwLock<Database>>) -> Self {
        Self { database }
    }

    /// Borrow the underlying database handle for read-only paths that do
    /// not flow through the write coordination point (EXPLAIN, stats).
    pub(crate) fn database(&self) -> &Arc<RwLock<Database>> {
        &self.database
    }

    /// Execute a Cypher statement under `options`, on the shared (parallel)
    /// path. The returned [`CypherResult`] carries
    /// `write_stats.applied_index` = the committed Raft index of the write
    /// (`None` for reads and for a store with no log).
    ///
    /// A session `SET` command is refused here: a server runs statements of
    /// many clients against one database, so a setting belongs to the client
    /// session that names it and is carried in `options`, never written into
    /// the database where every other client's statements would read it.
    ///
    /// A statement that must be admitted again comes back with its
    /// parameters. The database is given back for a wait of a change of the
    /// catalog ([`StatementCalls::execute_admitted`]).
    pub(crate) fn execute(
        &self,
        query: &str,
        params: Option<HashMap<String, Value>>,
        source: Option<&SourceContext>,
        options: &StatementOptions,
    ) -> Result<AdmittedRun<CypherResult, Option<HashMap<String, Value>>>, DatabaseError> {
        StatementCalls::sharing(&self.database, options.deadline)
            .execute_admitted(query, params, source, options)
    }

    /// [`Self::execute`] as a first step
    /// ([`Database::execute_cypher_shared_first_step`]): work the step does
    /// not bound is left to [`Self::run_rest`].
    pub(crate) fn execute_first_step(
        &self,
        query: &str,
        params: Option<HashMap<String, Value>>,
        source: Option<&SourceContext>,
        options: &StatementOptions,
    ) -> Result<FirstStep, DatabaseError> {
        self.read_handle(options.deadline)?
            .execute_cypher_shared_first_step(query, params, source, options)
    }

    /// Run the rest of a statement whose first step stopped.
    pub(crate) fn run_rest(
        &self,
        rest: StatementRest,
        deadline: Option<std::time::Instant>,
    ) -> Result<CypherResult, DatabaseError> {
        self.read_handle(deadline)?.run_rest(rest)
    }

    /// The database for one statement: a writer holding or waiting for the
    /// handle makes this wait, within the statement's time.
    fn read_handle(
        &self,
        deadline: Option<std::time::Instant>,
    ) -> Result<parking_lot::RwLockReadGuard<'_, Database>, DatabaseError> {
        Ok(match self.database.try_read() {
            Some(database) => database,
            None => match deadline {
                Some(at) => {
                    coordinode_core::blocking::may_block(|| self.database.try_read_until(at))
                        .ok_or(DatabaseError::Budget(
                            coordinode_core::budget::BudgetStop::Deadline,
                        ))?
                }
                None => coordinode_core::blocking::may_block(|| self.database.read()),
            },
        })
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;
