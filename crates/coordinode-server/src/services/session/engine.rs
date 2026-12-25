//! Database-backed [`CursorEngine`] for the gRPC session binding.
//!
//! Opens a server-side cursor over the embedded [`Database`]. Two cursor shapes
//! back the same [`QueryCursor`] protocol:
//!
//! - **Keyset** ([`KeysetCursor`]): for a non-blocking single-`NodeScan` plan
//!   (read, auto-commit). The cursor pins one MVCC snapshot and pages by storage
//!   key, so memory stays `O(batch)` no matter the result size and the snapshot
//!   is stable for the cursor's life.
//! - **Materialize-once** ([`MaterializedCursor`]): for everything else, a
//!   blocking operator (sort, aggregate, `DISTINCT`), a multi-source plan
//!   (traverse, join, union), a bounded `LIMIT`/`SKIP`, or an interactive
//!   transaction. The plan runs to completion and the rows page out of memory.
//!
//! [`Database::keyset_pageable`] is the classifier that routes between them.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use coordinode_core::graph::types::Value;
use coordinode_core::txn::command::{ExpectedVersion, TransactionId};
use coordinode_core::txn::operation::OperationDescriptor;
use coordinode_core::txn::read_concern::Readiness;
use coordinode_core::txn::transaction::CommitReceipt;
use coordinode_embed::db::{
    AdmittedRun, CommitOptions, RollbackOptions, SessionSetting, StatementOptions,
    TransactionOptions,
};
use coordinode_embed::{Database, DatabaseError};
use coordinode_query::advisor::source::{self, SourceContext, grpc_keys};
use coordinode_query::executor::row::Row;
use coordinode_query::executor::runner::WriteStats;
use coordinode_session::{
    BeginReady, BeginStep, ConnectionSettings, CursorEngine, EngineError, InTransaction, Opening,
    PreparedStatement, Preparing, QueryCursor, SessionStats, StatementCall, StatementSource,
};
// no-std: spin::RwLock (drop-in).
use parking_lot::RwLock;

use coordinode_core::txn::command::ActingContext;
use coordinode_embed::replication::routing::{
    RoutedBegin, RoutedCommit, RoutedRollback, RoutedRows, RoutedSettings, RoutedStatement,
    TransactionStart as RoutedStart,
};

use super::failure;
use crate::services::cypher::{db_error_to_status, read_concern_level, read_preference};
use crate::services::statement::{
    Admission, Admitted, ReadForward, Requested, StatementExecutor, Submitted, columns_and_values,
    leader_hint,
};
use coordinode_embed::replication::executor::routed_settings;

/// Storage keys scanned per keyset page. Independent of the client's batch size:
/// a page may yield fewer output rows than this when a `Filter` rejects some, so
/// the cursor refills across pages until the client's batch is full or the scan
/// is exhausted.
const KEYSET_PAGE: usize = 1024;

/// Keyset pages the cursors of this process fetched: a test counts the pages
/// one Session read took (nextest runs each test in a process of its own).
#[cfg(test)]
static KEYSET_PAGES_FETCHED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// A [`CursorEngine`] that runs statements through the embedded [`Database`],
/// on the same path as the unary RPC: settings, fence, forwarding, execution
/// and the advisor.
pub struct DatabaseCursorEngine {
    executor: StatementExecutor,
    /// Who every statement, transaction and routed command of the session
    /// acts as, fixed when it opened.
    actor: ActingContext,
}

impl DatabaseCursorEngine {
    /// An engine that runs statements through `executor`, as the context the
    /// executor is bound to.
    ///
    /// # Errors
    ///
    /// `UNAUTHENTICATED` for an executor bound to no principal under
    /// principal access.
    pub(crate) fn acting(executor: StatementExecutor) -> Result<Self, tonic::Status> {
        let actor = executor.actor()?.clone();
        Ok(Self { executor, actor })
    }

    /// Test builds: an engine over an executor of explicitly trusted access,
    /// as [`StatementExecutor::new`] builds one.
    #[cfg(test)]
    #[allow(clippy::expect_used)]
    pub(crate) fn from_executor(executor: StatementExecutor) -> Self {
        Self::acting(executor).expect("an executor of trusted access is bound")
    }

    fn database(&self) -> &Arc<RwLock<Database>> {
        self.executor.database()
    }

    /// Check and fence an autonomous statement. The fence waits on the
    /// consensus node, which only a cluster has: the session calls in from
    /// the blocking pool, where waiting on the runtime is allowed. With the
    /// admission comes whether the statement writes, as its plan says: an
    /// admission naming another member does not tell.
    fn admit(
        &self,
        statement: Submitted<'_>,
        requested: &Requested,
    ) -> Result<(Admission, bool), EngineError> {
        let checked = self
            .executor
            .check(statement, requested)
            .map_err(engine_error)?;
        let writes = checked.writes();
        if !self.executor.needs_fence() {
            return Ok((
                Admission::Run(Box::new(self.executor.admit_standalone(checked))),
                writes,
            ));
        }
        let runtime = tokio::runtime::Handle::try_current()
            .map_err(|e| EngineError::internal(format!("no runtime to fence the read on: {e}")))?;
        runtime
            .block_on(self.executor.fence(checked, false))
            .map(|admission| (admission, writes))
            .map_err(engine_error)
    }

    /// Run `statement` at `member` and page its answer off the wire as the
    /// client asks for rows: nothing beyond one received batch is held here.
    /// A Cancel thrown meanwhile drops the call, and with it the statement
    /// there. `reads` is whether the statement only reads, as its plan said
    /// here.
    fn routed(
        &self,
        member: u64,
        statement: RoutedStatement,
        cancel: &coordinode_core::budget::CancelFlag,
        reads: bool,
    ) -> Result<Box<dyn QueryCursor>, EngineError> {
        let led = statement.transaction.is_none();
        let rows = self.block_on_routed(cancel, self.executor.route_rows(member, statement))?;
        Ok(Box::new(RoutedCursor {
            rows,
            cancel: cancel.clone(),
            led,
            reads,
            history: self.executor.history(),
        }))
    }

    /// Start `statement` at `member` on the runtime: until the member answers
    /// (after whatever it waits for there) this one holds no thread, and a
    /// Cancel thrown meanwhile drops the call. The rows are paged as
    /// [`Self::routed`]'s are.
    async fn routed_async(
        &self,
        member: u64,
        statement: RoutedStatement,
        cancel: coordinode_core::budget::CancelFlag,
        reads: bool,
    ) -> Result<Box<dyn PreparedStatement>, EngineError> {
        let led = statement.transaction.is_none();
        let rows = unless_cancelled(&cancel, self.executor.route_rows(member, statement)).await?;
        Ok(Box::new(Opened(Box::new(RoutedCursor {
            rows,
            cancel,
            led,
            reads,
            history: self.executor.history(),
        }))))
    }

    /// Wait on the blocking pool for `call`, a command routed to another
    /// member, unless the statement's Cancel is thrown first.
    fn block_on_routed<T>(
        &self,
        cancel: &coordinode_core::budget::CancelFlag,
        call: impl std::future::Future<Output = Result<T, DatabaseError>>,
    ) -> Result<T, EngineError> {
        let runtime = tokio::runtime::Handle::try_current().map_err(|e| {
            EngineError::internal(format!("no runtime to reach another member on: {e}"))
        })?;
        runtime.block_on(unless_cancelled(cancel, call))
    }

    /// The member every command of a transaction runs at, when it is not this
    /// one.
    fn transaction_leader(&self) -> Result<Option<u64>, EngineError> {
        self.executor.transaction_leader().map_err(engine_error)
    }

    /// An autonomous session statement as routed to the leader: the settings
    /// the session named go with it, the leader does not know the session.
    fn autonomous(
        &self,
        query: &str,
        params: Option<HashMap<String, Value>>,
        requested: &Requested,
        source: Option<SourceContext>,
    ) -> RoutedStatement {
        RoutedStatement {
            namespace: self.executor.namespace(),
            actor: self.actor.clone(),
            query: query.to_string(),
            params: params.unwrap_or_default(),
            settings: routed_settings(requested),
            transaction: None,
            operation: requested.operation,
            // A session statement has no call deadline; its stream lives on,
            // and Cancel stops it.
            deadline: None,
            source,
            start: None,
            for_update: false,
        }
    }

    /// An autonomous session read this member is behind for, as sent to
    /// `forward.to`: its preference and what is left of its wait go with it.
    fn forwarded(
        &self,
        query: &str,
        params: Option<HashMap<String, Value>>,
        requested: &Requested,
        forward: &ReadForward,
        source: Option<SourceContext>,
    ) -> RoutedStatement {
        RoutedStatement {
            settings: coordinode_embed::replication::executor::forwarded_read_settings(
                requested, forward,
            ),
            ..self.autonomous(query, params, requested, source)
        }
    }
}

/// Wait for `call`, a command routed to another member, unless `cancel` is
/// thrown first.
async fn unless_cancelled<T>(
    cancel: &coordinode_core::budget::CancelFlag,
    call: impl std::future::Future<Output = Result<T, DatabaseError>>,
) -> Result<T, EngineError> {
    tokio::select! {
        biased;
        () = cancel.thrown() => Err(engine_error(DatabaseError::Budget(
            coordinode_core::budget::BudgetStop::Cancelled,
        ))),
        answered = call => answered.map_err(engine_error),
    }
}

/// A statement of `transaction` as routed to the leader that holds it, in
/// `engine`'s namespace and for its caller: the session's vector settings go
/// with it, its concerns are the transaction's, and it carries what is left
/// of its time until `deadline`.
fn transaction_statement(
    engine: &DatabaseCursorEngine,
    query: &str,
    params: Option<HashMap<String, Value>>,
    settings: &ConnectionSettings,
    source: Option<SourceContext>,
    transaction: &InTransaction,
    deadline: Option<Instant>,
) -> RoutedStatement {
    RoutedStatement {
        namespace: engine.executor.namespace(),
        actor: engine.actor.clone(),
        query: query.to_string(),
        params: params.unwrap_or_default(),
        settings: RoutedSettings {
            vector_consistency: settings.vector_consistency,
            vector_build_wait: settings.vector_build_wait,
            query_memory_limit: settings.query_memory_limit,
            ..RoutedSettings::default()
        },
        transaction: Some(transaction.id),
        operation: None,
        deadline: deadline.map(|at| at.saturating_duration_since(Instant::now())),
        source,
        // The transaction's first statement opens it, in the same step.
        start: transaction
            .start
            .as_ref()
            .map(|start| transaction_start(&start.settings, start.operation.as_ref())),
        for_update: transaction.for_update,
    }
}

/// How a transaction opens with `settings`, the session's at its begin: its
/// concerns and timeout outcome, a setting the session never named being the
/// leader's, and the operation its commit carries out.
fn transaction_start(
    settings: &ConnectionSettings,
    operation: Option<&OperationDescriptor>,
) -> RoutedStart {
    RoutedStart {
        read_concern: settings
            .read_concern
            .and_then(|level| read_concern_level("", i32::from(level)).ok().flatten()),
        write_concern: settings.write_concern,
        timeout_outcome: settings.timeout_outcome,
        operation: operation.copied(),
        after_ts: settings.after_ts,
        readiness: readiness_of(settings),
    }
}

/// The readiness `settings` resolve to: what the statement or its session
/// named, else the ordinary wait.
fn readiness_of(settings: &ConnectionSettings) -> Readiness {
    settings.readiness.unwrap_or_default()
}

impl CursorEngine for DatabaseCursorEngine {
    fn session_setting(&self, query: &str) -> Option<Result<ConnectionSettings, EngineError>> {
        Database::parse_session_set(query).map(|setting| match setting {
            Ok(SessionSetting::VectorConsistency(mode)) => Ok(ConnectionSettings {
                vector_consistency: Some(mode),
                ..ConnectionSettings::default()
            }),
            Ok(SessionSetting::VectorBuildWait(wait)) => Ok(ConnectionSettings {
                vector_build_wait: Some(wait),
                ..ConnectionSettings::default()
            }),
            Ok(SessionSetting::QueryMemoryLimit(bytes)) => Ok(ConnectionSettings {
                query_memory_limit: Some(bytes),
                ..ConnectionSettings::default()
            }),
            Err(refused) => Err(engine_error(refused.into())),
        })
    }

    fn open_cursor(
        &self,
        query: &str,
        params: HashMap<String, Value>,
        transaction: Option<&InTransaction>,
        settings: &ConnectionSettings,
        source: Option<&StatementSource>,
        operation: Option<&OperationDescriptor>,
        cancel: &coordinode_core::budget::CancelFlag,
        until: Option<Instant>,
    ) -> Result<Box<dyn QueryCursor>, EngineError> {
        let params = if params.is_empty() {
            None
        } else {
            Some(params)
        };
        let source = source.and_then(source_context);
        // Fixed at its receipt: a session has no call deadline.
        let deadline = until;
        // A statement of an interactive transaction reads at the snapshot
        // pinned when it began and buffers its writes until the commit: no
        // fence and no commit of its own here. Its session's vector settings
        // still apply.
        if let Some(transaction) = transaction {
            // Another member leads: the statement runs there.
            if let Some(leader) = self.transaction_leader()? {
                let statement = transaction_statement(
                    self,
                    query,
                    params,
                    settings,
                    source,
                    transaction,
                    deadline,
                );
                // The session ends any statement of a transaction with its
                // time; nothing to tell here.
                return self.routed(leader, statement, cancel, false);
            }
            // The transaction's first statement opens it, in the same step.
            if let Some(start) = transaction.start.as_ref() {
                let start = transaction_start(&start.settings, start.operation.as_ref());
                self.begin_here(transaction.id, start, deadline, Some(cancel))?;
            }
            let options = StatementOptions {
                vector_consistency: settings.vector_consistency,
                vector_build_wait: settings.vector_build_wait,
                query_memory_limit: settings.query_memory_limit,
                deadline,
                cancel: Some(cancel.clone()),
                for_update: transaction.for_update,
                actor: Some(self.actor.clone()),
                ..StatementOptions::default()
            };
            let rows = coordinode_embed::StatementCalls::sharing(self.database(), deadline)
                .execute_in_transaction(transaction.id, query, params, &options)
                .map_err(engine_error)?;
            let (columns, rows) = columns_and_values(&rows);
            return Ok(Box::new(MaterializedCursor {
                columns,
                rows: rows.into_iter(),
                stats: SessionStats::default(),
                reads: false,
            }));
        }

        let start = Instant::now();
        let requested = requested(settings, cancel, operation, deadline);
        let mut params = params;
        loop {
            let (admission, writes) = self.admit(
                Submitted::new(query, &|name| params.as_ref()?.get(name).cloned()),
                &requested,
            )?;
            match self.run_admission(
                query,
                params,
                source.clone(),
                &requested,
                admission,
                writes,
                cancel,
                start,
                false,
            )? {
                AdmittedRun::Done(Opening::Opened(cursor)) => return Ok(cursor),
                AdmittedRun::Done(Opening::Rest(_) | Opening::AdmitAgain(_)) => {
                    return Err(EngineError::internal(
                        "a statement run whole was left with a rest",
                    ));
                }
                AdmittedRun::AdmitAgain(back) => params = back,
            }
        }
    }

    fn prepare(&self, slot: &mut Option<StatementCall>) -> Option<Preparing> {
        // Standalone only a causal bound a transaction's start carries waits
        // on others; a statement of a transaction otherwise runs as one. An
        // autonomous statement is checked and admitted below either way, so
        // a read among them opens in place.
        if !self.executor.needs_fence()
            && let Some(transaction) = slot.as_ref()?.transaction.as_ref()
        {
            let settings = &transaction.start.as_ref()?.settings;
            if settings.after_ts.is_none() || readiness_of(settings) == Readiness::Immediate {
                return None;
            }
        }
        let engine = Self {
            executor: self.executor.clone(),
            actor: self.actor.clone(),
        };
        // Another member leads the transaction: the statement runs there, its
        // start's wait included, and this member only waits for its answer.
        if slot.as_ref()?.transaction.is_some()
            && let Ok(Some(leader)) = self.transaction_leader()
        {
            let call = slot.take()?;
            return Some(Box::pin(async move {
                let StatementCall {
                    query,
                    params,
                    transaction,
                    settings,
                    source,
                    cancel,
                    until,
                    ..
                } = call;
                let transaction = transaction.ok_or_else(|| {
                    EngineError::internal("a transaction's statement lost its transaction")
                })?;
                let params = (!params.is_empty()).then_some(params);
                let source = source.as_deref().and_then(source_context);
                let statement = transaction_statement(
                    &engine,
                    &query,
                    params,
                    &settings,
                    source,
                    &transaction,
                    until,
                );
                // The session ends any statement of a transaction with its
                // time; nothing to tell here.
                engine.routed_async(leader, statement, cancel, false).await
            }));
        }
        let Some(transaction) = slot.as_ref()?.transaction.as_ref() else {
            let call = slot.take()?;
            return Some(Box::pin(async move {
                let start = Instant::now();
                let requested = requested(
                    &call.settings,
                    &call.cancel,
                    call.operation.as_ref(),
                    call.until,
                );
                let checked = engine
                    .executor
                    .check(
                        Submitted::new(&call.query, &|name| call.params.get(name).cloned()),
                        &requested,
                    )
                    .map_err(engine_error)?;
                let writes = checked.writes();
                let mut admission = engine
                    .executor
                    .fence(checked, false)
                    .await
                    .map_err(engine_error)?;
                let mut requested = requested;
                // A read this member is behind for goes once to where its
                // preference permits; proven not sent, it is served here
                // with what is left of its wait.
                if let Admission::ForwardRead(forward) = admission {
                    let params = (!call.params.is_empty()).then(|| call.params.clone());
                    let source = call.source.as_deref().and_then(source_context);
                    let statement =
                        engine.forwarded(&call.query, params, &requested, &forward, source);
                    let routed = tokio::select! {
                        biased;
                        () = call.cancel.thrown() => {
                            return Err(engine_error(DatabaseError::Budget(
                                coordinode_core::budget::BudgetStop::Cancelled,
                            )));
                        }
                        routed = engine.executor.route_rows(forward.to, statement) => routed,
                    };
                    match routed {
                        Ok(rows) => {
                            return Ok(Box::new(Opened(Box::new(RoutedCursor {
                                rows,
                                cancel: call.cancel.clone(),
                                led: true,
                                // Only a read is forwarded this way.
                                reads: true,
                                history: engine.executor.history(),
                            })))
                                as Box<dyn PreparedStatement>);
                        }
                        // Proven not run there (unreachable, or no room for
                        // it): served here with what is left of its wait.
                        Err(DatabaseError::PeerUnreachable { .. } | DatabaseError::MemberBusy) => {
                            let admitted = engine
                                .executor
                                .admit_unsent(
                                    Submitted::new(&call.query, &|name| {
                                        call.params.get(name).cloned()
                                    }),
                                    &requested,
                                    &forward,
                                )
                                .await
                                .map_err(engine_error)?;
                            requested.readiness = forward.readiness;
                            admission = Admission::Run(admitted);
                        }
                        Err(e) => return Err(engine_error(e)),
                    }
                }
                // Named for the leader: it runs there, and this member only
                // waits for its answer, holding no thread.
                if let Admission::Forward(leader) = admission {
                    let StatementCall {
                        query,
                        params,
                        source,
                        cancel,
                        ..
                    } = call;
                    let params = (!params.is_empty()).then_some(params);
                    let source = source.as_deref().and_then(source_context);
                    let statement = engine.autonomous(&query, params, &requested, source);
                    return engine
                        .routed_async(leader, statement, cancel, !writes)
                        .await;
                }
                Ok(Box::new(Fenced {
                    engine,
                    call,
                    requested,
                    admission,
                    writes,
                    start,
                }) as Box<dyn PreparedStatement>)
            }));
        };
        // A transaction's first statement on the member that leads it waits
        // here for its start's causal bound, or the closed bound its view
        // stands on, which its start then meets at once; any other runs as
        // one.
        let start = transaction
            .start
            .as_ref()
            .map(|start| transaction_start(&start.settings, start.operation.as_ref()))
            .filter(|start| self.start_is_awaited(start))?;
        if !matches!(self.transaction_leader(), Ok(None)) {
            return None;
        }
        let call = slot.take()?;
        Some(Box::pin(async move {
            // Within the statement's time, fixed at its receipt.
            let deadline = call.until;
            engine
                .executor
                .await_start_bound(
                    start.after_ts,
                    start.read_concern,
                    start.readiness,
                    deadline,
                    Some(&call.cancel),
                )
                .await
                .map_err(engine_error)?;
            Ok(Box::new(Waited { engine, call }) as Box<dyn PreparedStatement>)
        }))
    }

    fn prepare_begin(
        &self,
        transaction: TransactionId,
        settings: &ConnectionSettings,
        operation: Option<&OperationDescriptor>,
        until: Option<std::time::Instant>,
        cancel: &coordinode_core::budget::CancelFlag,
    ) -> Option<BeginReady> {
        let start = transaction_start(settings, operation);
        let (executor, cancel) = (self.executor.clone(), cancel.clone());
        let actor = self.actor.clone();
        match self.transaction_leader() {
            // A transaction is held by the leader: the whole start runs
            // there, its wait included and ended by the command's deadline,
            // and this member only waits for its answer.
            Ok(Some(leader)) => Some(Box::pin(async move {
                let router = executor.router(leader).map_err(engine_error)?;
                unless_cancelled(
                    &cancel,
                    router.begin(
                        RoutedBegin::new(executor.namespace(), transaction, actor, start)
                            .until(until),
                    ),
                )
                .await?;
                Ok(BeginStep::Begun)
            })),
            // This member leads, or stands alone: the start's causal bound, or
            // the closed bound its view stands on, is waited for here, and the
            // start then meets it at once. Standalone there is nothing to
            // establish for a start refusing at once.
            Ok(None) if self.start_is_awaited(&start) => Some(Box::pin(async move {
                executor
                    .await_start_bound(
                        start.after_ts,
                        start.read_concern,
                        start.readiness,
                        until,
                        Some(&cancel),
                    )
                    .await
                    .map_err(engine_error)?;
                Ok(BeginStep::Ready)
            })),
            _ => None,
        }
    }

    fn begin_transaction(
        &self,
        transaction: TransactionId,
        settings: &ConnectionSettings,
        operation: Option<&OperationDescriptor>,
        until: Option<std::time::Instant>,
        cancel: &coordinode_core::budget::CancelFlag,
    ) -> Result<(), EngineError> {
        let start = transaction_start(settings, operation);
        // A transaction is held by the leader: on another member it opens
        // there, within the command's deadline.
        if let Some(leader) = self.transaction_leader()? {
            let router = self.executor.router(leader).map_err(engine_error)?;
            return self.block_on_routed(
                cancel,
                router.begin(
                    RoutedBegin::new(
                        self.executor.namespace(),
                        transaction,
                        self.actor.clone(),
                        start,
                    )
                    .until(until),
                ),
            );
        }
        self.begin_here(transaction, start, until, Some(cancel))
    }

    fn commit_transaction(
        &self,
        transaction: TransactionId,
        operation: Option<&OperationDescriptor>,
        expect: &[ExpectedVersion],
        wait: coordinode_session::CommitWait<'_>,
    ) -> Result<CommitReceipt, EngineError> {
        // What is left of the command's time, counted at the hand-off: past
        // it, nothing is left to wait.
        let left = wait
            .until
            .map(|until| until.saturating_duration_since(std::time::Instant::now()));
        if let Some(leader) = self.transaction_leader()? {
            let router = self.executor.router(leader).map_err(engine_error)?;
            let commit = RoutedCommit {
                namespace: self.executor.namespace(),
                actor: self.actor.clone(),
                transaction,
                operation: operation.copied(),
                deadline: left,
                expect: expect.to_vec(),
                overlap_wait: wait.overlap,
            };
            // A cancel thrown while the commit waits at the leader drops the
            // call, which cancels it there before submission.
            return self.block_on_routed(wait.cancel, router.commit(commit));
        }
        coordinode_embed::StatementCalls::sharing(self.database(), None)
            .commit_transaction(
                transaction,
                &CommitOptions {
                    operation,
                    actor: Some(&self.actor),
                    expect,
                    overlap_wait: wait.overlap,
                    deadline: left,
                    cancel: Some(wait.cancel),
                },
            )
            .map_err(engine_error)
    }

    fn rollback_transaction(&self, transaction: TransactionId) -> Result<(), EngineError> {
        self.end_transaction(transaction)
    }

    fn busy(&self) -> coordinode_session::Failure {
        engine_error(DatabaseError::MemberBusy).0
    }

    fn statement_deadline(
        &self,
        received: Instant,
        settings: &ConnectionSettings,
    ) -> Option<Instant> {
        // A session has no call deadline: the statement's own timeout, its
        // session's, or this server's.
        self.executor
            .statement_deadline(received, settings.statement_timeout, None)
    }

    fn timed_out(&self) -> coordinode_session::Failure {
        engine_error(DatabaseError::Budget(
            coordinode_core::budget::BudgetStop::Deadline,
        ))
        .0
    }
}

impl DatabaseCursorEngine {
    /// Run an autonomous statement as `admission` says: here, as admitted, or
    /// at the leader it names. `writes` is whether it writes, as its plan
    /// said when it was checked. One that must be admitted again comes back
    /// with its parameters. Only a first `step` may leave a rest.
    #[allow(clippy::too_many_arguments)]
    fn run_admission(
        &self,
        query: &str,
        params: Option<HashMap<String, Value>>,
        source: Option<SourceContext>,
        requested: &Requested,
        admission: Admission,
        writes: bool,
        cancel: &coordinode_core::budget::CancelFlag,
        start: Instant,
        step: bool,
    ) -> Result<AdmittedRun<Opening, Option<HashMap<String, Value>>>, EngineError> {
        let opened = |cursor| AdmittedRun::Done(Opening::Opened(cursor));
        let admitted = match admission {
            Admission::Run(admitted) => admitted,
            Admission::Forward(leader_id) => {
                let statement = self.autonomous(query, params, requested, source);
                return self
                    .routed(leader_id, statement, cancel, !writes)
                    .map(opened);
            }
            // A read this member is behind for goes once to where its
            // preference permits; proven not sent, it is served here with
            // what is left of its wait.
            Admission::ForwardRead(forward) => {
                let statement =
                    self.forwarded(query, params.clone(), requested, &forward, source.clone());
                let runtime = tokio::runtime::Handle::try_current().map_err(|e| {
                    EngineError::internal(format!("no runtime to reach another member on: {e}"))
                })?;
                let routed = runtime.block_on(async {
                    tokio::select! {
                        biased;
                        () = cancel.thrown() => Err(DatabaseError::Budget(
                            coordinode_core::budget::BudgetStop::Cancelled,
                        )),
                        routed = self.executor.route_rows(forward.to, statement) => routed,
                    }
                });
                match routed {
                    Ok(rows) => {
                        return Ok(opened(Box::new(RoutedCursor {
                            rows,
                            cancel: cancel.clone(),
                            led: true,
                            // Only a read is forwarded this way.
                            reads: true,
                            history: self.executor.history(),
                        })));
                    }
                    // As above: not run there, served here.
                    Err(DatabaseError::PeerUnreachable { .. } | DatabaseError::MemberBusy) => {
                        runtime
                            .block_on(self.executor.admit_unsent(
                                Submitted::new(query, &|name| params.as_ref()?.get(name).cloned()),
                                requested,
                                &forward,
                            ))
                            .map_err(engine_error)?
                    }
                    Err(e) => return Err(engine_error(e)),
                }
            }
        };
        let fenced = SessionStats {
            served_by_leader: admitted.served_by_leader,
            read_as_of_ts: admitted.read_as_of_ts,
            ..SessionStats::default()
        };

        // Keyset path: an auto-commit read whose plan pages by a single
        // NodeScan pins one snapshot and pages by key, so memory stays one
        // page whatever the result size.
        if self.database().read().keyset_pageable(query) {
            // The cursor pins the latest complete snapshot; one below a causal
            // bound is refused before its first page, never served from
            // before it.
            // The statement's one budget for all its pages: its memory limit,
            // its deadline and its cancel, as when it runs in one call.
            let budget = self
                .database()
                .read()
                .statement_budget(&admitted.options())
                .map_err(engine_error)?;
            let cursor = KeysetCursor::open(
                Arc::clone(self.database()),
                self.actor.clone(),
                query.to_string(),
                params,
                source,
                admitted.read_concern.at_timestamp,
                admitted.read_concern.after_ts,
                fenced,
                budget,
            )?;
            // Counted at its first page; later pages are served as the
            // client asks for them.
            self.executor
                .observe_query(crate::services::statement::QueryKind::Read, start);
            return Ok(opened(Box::new(cursor)));
        }

        // A write that reaches a follower is refused by consensus and goes to
        // the leader, as on the unary path: nothing was applied here. Only a
        // follower needs the parameters again for that, so only a follower
        // keeps a copy; on the leader, a leadership lost mid-statement is
        // answered with NOT_LEADER and the leader to retry at.
        let retry =
            (self.executor.needs_fence() && !admitted.served_by_leader).then(|| params.clone());
        let ran = if step {
            // A first step that stops before work it does not bound leaves
            // its rest to the blocking pool, opened there with this answer's
            // stats.
            match self
                .executor
                .first_step(query, params, source.as_ref(), &admitted)
            {
                Ok(coordinode_embed::db::FirstStep::Done(result)) => Ok(AdmittedRun::Done(result)),
                Ok(coordinode_embed::db::FirstStep::Rest(rest)) => {
                    return Ok(AdmittedRun::Done(Opening::Rest(Box::new(
                        RestOfStatement {
                            executor: self.executor.clone(),
                            query: query.to_owned(),
                            rest,
                            admitted,
                            fenced,
                            writes,
                            start,
                        },
                    ))));
                }
                Err(e) => Err(e),
            }
        } else {
            self.executor
                .execute(query, params, source.as_ref(), &admitted)
        };
        let result = match ran {
            Ok(AdmittedRun::Done(result)) => result,
            Ok(AdmittedRun::AdmitAgain(params)) => return Ok(AdmittedRun::AdmitAgain(params)),
            Err(e) => match (leader_hint(&e), retry) {
                (Some(leader_id), Some(params)) => {
                    let statement = self.autonomous(query, params, requested, source);
                    return self
                        .routed(leader_id, statement, cancel, !writes)
                        .map(opened);
                }
                _ => return Err(engine_error(e)),
            },
        };
        Ok(opened(materialized(
            &result, &admitted, fenced, writes, start,
        )))
    }

    /// Whether `start` waits on the runtime before it opens here: for what
    /// the log has to establish on a replicated member, and standalone for a
    /// causal bound, unless it is refused at once with that bound not met.
    fn start_is_awaited(&self, start: &RoutedStart) -> bool {
        self.executor.start_waits(start.after_ts)
            || (start.after_ts.is_some() && start.readiness != Readiness::Immediate)
    }

    /// Open `transaction` on this member, which leads, as `start` says; a
    /// wait for its causal bound ends at `until` or with `cancel`, and the
    /// transaction is then not opened.
    fn begin_here(
        &self,
        transaction: TransactionId,
        start: RoutedStart,
        until: Option<std::time::Instant>,
        cancel: Option<&coordinode_core::budget::CancelFlag>,
    ) -> Result<(), EngineError> {
        // A causal bound, and the closed bound the view stands on, are
        // established on the log before the snapshot is pinned, as for a
        // read; the database then checks the snapshot.
        if self.executor.start_waits(start.after_ts) {
            let runtime = tokio::runtime::Handle::try_current().map_err(|e| {
                EngineError::internal(format!("no runtime to fence the start on: {e}"))
            })?;
            runtime
                .block_on(self.executor.await_start_bound(
                    start.after_ts,
                    start.read_concern,
                    start.readiness,
                    until,
                    cancel,
                ))
                .map_err(engine_error)?;
        }
        self.database()
            .read()
            .begin_transaction_as(
                transaction,
                &TransactionOptions {
                    actor: Some(self.actor.clone()),
                    read_concern: start.read_concern,
                    write_concern: start.write_concern,
                    timeout_outcome: start.timeout_outcome,
                    operation: start.operation,
                    after_ts: start.after_ts,
                    readiness: start.readiness,
                    deadline: until,
                    cancel: cancel.cloned(),
                },
            )
            .map_err(engine_error)
    }

    /// Roll back `transaction` at the leader that holds it.
    fn end_transaction(&self, transaction: TransactionId) -> Result<(), EngineError> {
        if let Some(leader) = self.transaction_leader()? {
            let router = self.executor.router(leader).map_err(engine_error)?;
            let rollback = RoutedRollback {
                namespace: self.executor.namespace(),
                actor: self.actor.clone(),
                transaction,
            };
            return self.block_on_routed(
                &coordinode_core::budget::CancelFlag::new(),
                router.rollback(rollback),
            );
        }
        coordinode_embed::StatementCalls::sharing(self.database(), None)
            .rollback_transaction(
                transaction,
                &RollbackOptions {
                    actor: Some(&self.actor),
                },
            )
            .map_err(engine_error)
    }
}

/// The cursor over a statement's whole answer: its rows, and the stats it
/// reports (a write its own commit and entry, a read its view).
fn materialized(
    result: &coordinode_embed::db::CypherResult,
    admitted: &Admitted,
    fenced: SessionStats,
    writes: bool,
    start: Instant,
) -> Box<dyn QueryCursor> {
    let (columns, rows) = columns_and_values(&result.rows);
    let written = write_stats(&result.write_stats);
    Box::new(MaterializedCursor {
        columns,
        rows: rows.into_iter(),
        stats: SessionStats {
            receipt: crate::services::causal::receipt(
                result.write_stats.commit_ts,
                result.write_stats.applied_index,
                result.write_stats.read_ts,
                admitted.history,
            ),
            execution_time_ms: start.elapsed().as_millis() as i64,
            served_by_leader: fenced.served_by_leader,
            read_as_of_ts: fenced.read_as_of_ts,
            ..written
        },
        reads: !writes,
    })
}

/// The rest of a read whose first step stopped in place: it opens on the
/// blocking pool, on the step's snapshot, plan and budget.
struct RestOfStatement {
    executor: StatementExecutor,
    query: String,
    rest: Box<coordinode_embed::db::StatementRest>,
    admitted: Box<Admitted>,
    fenced: SessionStats,
    writes: bool,
    start: Instant,
}

impl PreparedStatement for RestOfStatement {
    fn open(self: Box<Self>) -> Result<Opening, EngineError> {
        let Self {
            executor,
            query,
            rest,
            admitted,
            fenced,
            writes,
            start,
        } = *self;
        let result = executor
            .run_rest(&query, *rest, &admitted)
            .map_err(engine_error)?;
        Ok(Opening::Opened(materialized(
            &result, &admitted, fenced, writes, start,
        )))
    }
}

/// A statement already started where it runs: its cursor is all that is left.
struct Opened(Box<dyn QueryCursor>);

impl PreparedStatement for Opened {
    fn open(self: Box<Self>) -> Result<Opening, EngineError> {
        Ok(Opening::Opened(self.0))
    }

    /// Nothing is left to run: the cursor is handed over where it is.
    fn opens_in_place(&self) -> bool {
        true
    }
}

/// An autonomous statement whose read was fenced on the runtime: what is left
/// runs as the fence decided.
struct Fenced {
    engine: DatabaseCursorEngine,
    call: StatementCall,
    requested: Requested,
    admission: Admission,
    /// The statement writes, as its plan said when it was checked.
    writes: bool,
    start: Instant,
}

impl PreparedStatement for Fenced {
    fn open(self: Box<Self>) -> Result<Opening, EngineError> {
        self.run(false)
    }

    /// A read shaped as an exact index read, admitted to run here, as the
    /// unary path runs it.
    fn opens_in_place(&self) -> bool {
        self.in_place()
    }

    /// Its first step, in place: a read that stops before work the step
    /// does not bound leaves its rest for the blocking pool. A read
    /// cancelled before its task starts does not start.
    fn open_in_place(self: Box<Self>) -> Result<Opening, EngineError> {
        if self.call.cancel.is_cancelled() {
            return Err(engine_error(DatabaseError::Budget(
                coordinode_core::budget::BudgetStop::Cancelled,
            )));
        }
        crate::services::in_place::run(|| self.run(true))
    }
}

impl Fenced {
    /// Run what the fence decided: here as a first step when `step`, here
    /// whole, or where the fence sent it. One that must be admitted again
    /// is handed back to the session whole.
    fn run(self: Box<Self>, step: bool) -> Result<Opening, EngineError> {
        let Self {
            engine,
            mut call,
            requested,
            admission,
            writes,
            start,
        } = *self;
        let params = std::mem::take(&mut call.params);
        let params = (!params.is_empty()).then_some(params);
        let source = call.source.as_deref().and_then(source_context);
        Ok(
            match engine.run_admission(
                &call.query,
                params,
                source,
                &requested,
                admission,
                writes,
                &call.cancel,
                start,
                step,
            )? {
                AdmittedRun::Done(opening) => opening,
                AdmittedRun::AdmitAgain(params) => {
                    call.params = params.unwrap_or_default();
                    Opening::AdmitAgain(Box::new(call))
                }
            },
        )
    }

    /// Admitted to run here, and a read.
    fn in_place(&self) -> bool {
        match &self.admission {
            Admission::Run(admitted) => self.engine.executor.runs_in_place(admitted),
            Admission::Forward(_) | Admission::ForwardRead(_) => false,
        }
    }
}

/// A transaction's first statement whose start's causal bound was met on the
/// runtime: it opens the transaction and runs as any other.
struct Waited {
    engine: DatabaseCursorEngine,
    call: StatementCall,
}

impl PreparedStatement for Waited {
    fn open(self: Box<Self>) -> Result<Opening, EngineError> {
        let Self { engine, call } = *self;
        engine
            .open_cursor(
                &call.query,
                call.params,
                call.transaction.as_ref(),
                &call.settings,
                call.source.as_deref(),
                call.operation.as_ref(),
                &call.cancel,
                call.until,
            )
            .map(Opening::Opened)
    }
}

/// A database failure as the session reports it: the same status, reason and
/// details the unary path answers with, so a client of either path retries,
/// redirects or gives up on the same signal.
fn engine_error(err: DatabaseError) -> EngineError {
    EngineError(failure(&db_error_to_status(err)))
}

/// The advisor's view of where a session statement came from, read the way
/// the unary path reads its metadata: a statement with no file has no
/// location, and a Windows path counts as the same one written with `/`.
fn source_context(source: &StatementSource) -> Option<SourceContext> {
    let get = |key: &str| -> Option<String> {
        let value = match key {
            grpc_keys::FILE => source.file.clone(),
            grpc_keys::LINE => source.line.to_string(),
            grpc_keys::FUNCTION => source.function.clone(),
            grpc_keys::APP => source.app.clone(),
            grpc_keys::VERSION => source.version.clone(),
            _ => return None,
        };
        (!value.is_empty()).then_some(value)
    };
    source::extract_from_map(
        &get,
        grpc_keys::FILE,
        grpc_keys::LINE,
        grpc_keys::FUNCTION,
        grpc_keys::APP,
        grpc_keys::VERSION,
    )
}

/// The settings a session statement runs under, as the executor takes them.
/// A level or preference of zero is the wire's "unspecified": the server's
/// default, like a setting left out. The binding admits only values the
/// server knows into a session's settings, so none is refused here. `cancel`
/// is the switch the session's Cancel throws; `deadline` is when the
/// statement's own timeout ends it.
fn requested(
    settings: &ConnectionSettings,
    cancel: &coordinode_core::budget::CancelFlag,
    operation: Option<&OperationDescriptor>,
    deadline: Option<Instant>,
) -> Requested {
    Requested {
        read_concern: settings
            .read_concern
            .and_then(|level| read_concern_level("", i32::from(level)).ok().flatten()),
        after_ts: settings.after_ts.unwrap_or(0),
        after_position: settings.after_position,
        readiness: readiness_of(settings),
        at_timestamp: settings.at_timestamp.unwrap_or(0),
        read_preference: settings
            .read_preference
            .and_then(|preference| read_preference("", i32::from(preference)).ok().flatten()),
        write_concern: settings.write_concern,
        vector_consistency: settings.vector_consistency,
        vector_build_wait: settings.vector_build_wait,
        query_memory_limit: settings.query_memory_limit,
        // A session's stream lives on: the statement's own timeout, counted
        // from its receipt, ends it, and Cancel stops it earlier.
        deadline,
        // The deadline already holds the statement's, the session's or the
        // server's timeout.
        statement_timeout: Some(coordinode_core::txn::command::StatementTimeout::Unlimited),
        cancel: Some(cancel.clone()),
        operation: operation.copied(),
    }
}

/// A keyset-resumable cursor: pins one MVCC snapshot and pages the result by
/// storage key through [`Database::execute_cypher_paged`].
///
/// The first non-empty page is prefetched at open so [`columns`](QueryCursor::columns)
/// is known before the first batch; `read_ts` is then echoed into every later
/// page so the whole scan reads against the same snapshot.
struct KeysetCursor {
    database: Arc<RwLock<Database>>,
    /// Who every page reads as: the session's context, so each page is
    /// disclosed only where it may read now.
    actor: ActingContext,
    query: String,
    params: Option<HashMap<String, Value>>,
    /// The client's call site, for the advisor record of the cursor.
    source: Option<SourceContext>,
    /// What the cursor is recorded as once read to its end, from its first
    /// page; `None` when the database recorded nothing then, or recorded.
    advice: Option<coordinode_embed::db::CursorAdvice>,
    columns: Vec<String>,
    /// Pinned snapshot timestamp, set from the first page.
    read_ts: Option<u64>,
    /// The causal bound the first page's view must hold.
    not_below: Option<u64>,
    /// Keyset resume token for the next page (`None` once exhausted).
    resume: Option<Vec<u8>>,
    exhausted: bool,
    pending: VecDeque<Vec<Value>>,
    stats: SessionStats,
    /// What the fence learned: the applied index the read was served at,
    /// whether the leader served it, and what a read-only member's read is as
    /// of. Every page reads the snapshot pinned when the cursor opened, so it
    /// holds for the whole scan.
    fenced: SessionStats,
    /// Time spent reading pages so far.
    busy: std::time::Duration,
    /// The statement's budget, shared by every page it reads.
    budget: Arc<coordinode_core::budget::QueryBudget>,
}

impl KeysetCursor {
    /// Open the cursor, prefetching pages until the first row is found (so the
    /// column header is known) or the scan is exhausted. `at` pins the scan to
    /// that snapshot; `None` pins a fresh one. `budget` is the statement's
    /// own, which every page reads under.
    #[allow(clippy::too_many_arguments)]
    fn open(
        database: Arc<RwLock<Database>>,
        actor: ActingContext,
        query: String,
        params: Option<HashMap<String, Value>>,
        source: Option<SourceContext>,
        at: Option<u64>,
        not_below: Option<u64>,
        fenced: SessionStats,
        budget: Arc<coordinode_core::budget::QueryBudget>,
    ) -> Result<Self, EngineError> {
        let mut cursor = Self {
            database,
            actor,
            query,
            params,
            source,
            advice: None,
            columns: Vec::new(),
            read_ts: at,
            not_below,
            resume: None,
            exhausted: false,
            pending: VecDeque::new(),
            stats: fenced.clone(),
            fenced,
            busy: std::time::Duration::ZERO,
            budget,
        };
        // Drive the scan until columns are established. A heavy Filter can empty
        // a leading page while later pages still produce rows, so loop rather
        // than trust the first page alone.
        while cursor.columns.is_empty() && !cursor.exhausted {
            cursor.fetch_page()?;
        }
        Ok(cursor)
    }

    /// Fetch the next keyset page, extend `pending`, and advance the resume
    /// token + exhaustion flag. Establishes `columns` from the first row seen.
    fn fetch_page(&mut self) -> Result<(), EngineError> {
        #[cfg(test)]
        KEYSET_PAGES_FETCHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let started = Instant::now();
        let mut page = self
            .database
            .read()
            .execute_cypher_paged_as(
                Some(&self.actor),
                &self.query,
                self.params.clone(),
                self.read_ts,
                self.not_below,
                self.resume.clone(),
                KEYSET_PAGE,
                Some(Arc::clone(&self.budget)),
            )
            .map_err(engine_error)?;
        self.busy += started.elapsed();
        self.read_ts = Some(page.read_ts);
        self.resume = page.last_key;
        self.exhausted = page.exhausted;
        // The first page names what the cursor is recorded as; read to its
        // end, it is one execution for the advisor, with its pages' engine
        // time and not the client's pauses.
        if page.advice.is_some() {
            self.advice = page.advice.take();
        }
        if self.exhausted
            && let Some(advice) = self.advice.take()
        {
            self.database
                .read()
                .record_cursor(advice, self.busy, self.source.as_ref());
        }
        // The page's view is the cursor's pinned snapshot, the same for every
        // page, so its receipt holds for the whole scan.
        self.stats = SessionStats {
            receipt: crate::services::causal::receipt(None, None, page.write_stats.read_ts, None),
            served_by_leader: self.fenced.served_by_leader,
            read_as_of_ts: self.fenced.read_as_of_ts,
            execution_time_ms: self.busy.as_millis() as i64,
            ..write_stats(&page.write_stats)
        };
        if self.columns.is_empty()
            && let Some(first) = page.rows.first()
        {
            self.columns = first.keys().cloned().collect();
        }
        for row in &page.rows {
            self.pending.push_back(project_row(row, &self.columns));
        }
        Ok(())
    }
}

impl QueryCursor for KeysetCursor {
    fn columns(&self) -> Vec<String> {
        self.columns.clone()
    }

    fn next_batch(&mut self, max: usize) -> Result<Vec<Vec<Value>>, EngineError> {
        // Refill until the batch is full or the scan is drained. Filters may
        // make a page yield fewer rows than it scanned, so several pages can be
        // needed to satisfy one batch.
        while self.pending.len() < max && !self.exhausted {
            self.fetch_page()?;
        }
        let n = max.min(self.pending.len());
        Ok(self.pending.drain(..n).collect())
    }

    fn ready(&mut self, max: usize) -> coordinode_session::Ready {
        // What `next_batch` would return without fetching: a full batch held,
        // or the rest of a drained scan. A short batch of a scan still going
        // is topped up there, so it is not taken here.
        if self.pending.is_empty() {
            return if self.exhausted {
                coordinode_session::Ready::End
            } else {
                coordinode_session::Ready::Pull
            };
        }
        if self.pending.len() < max && !self.exhausted {
            return coordinode_session::Ready::Pull;
        }
        let n = max.min(self.pending.len());
        coordinode_session::Ready::Rows(self.pending.drain(..n).collect())
    }

    fn stats(&self) -> SessionStats {
        self.stats.clone()
    }

    /// A keyset-paged plan is a read: a write is never paged.
    fn reads(&self) -> bool {
        true
    }
}

/// Project a single executor row onto the established column order, filling
/// missing columns with `Null` so every page's row width matches the header.
fn project_row(row: &Row, columns: &[String]) -> Vec<Value> {
    columns
        .iter()
        .map(|col| row.get(col).cloned().unwrap_or(Value::Null))
        .collect()
}

fn write_stats(ws: &WriteStats) -> SessionStats {
    SessionStats {
        nodes_created: ws.nodes_created as i64,
        nodes_deleted: ws.nodes_deleted as i64,
        edges_created: ws.edges_created as i64,
        edges_deleted: ws.edges_deleted as i64,
        properties_set: ws.properties_set as i64,
        // The version of what this statement wrote, when it committed on its
        // own; zero otherwise, which is what the session protocol documents.
        commit_ts: ws.commit_ts.unwrap_or(0),
        ..SessionStats::default()
    }
}

/// A cursor over a statement another member runs: each `next_batch` reads
/// the next rows off the wire, so the session holds at most one received
/// batch and the executing member waits for the client. Called from the
/// blocking pool, where waiting on the runtime is allowed.
struct RoutedCursor {
    rows: RoutedRows,
    cancel: coordinode_core::budget::CancelFlag,
    /// The statement ran at the leader on its own, not in a transaction.
    led: bool,
    /// The statement only reads, as its plan said on this member; its
    /// statistics arrive only with the end of its answer.
    reads: bool,
    /// The history the leader's log positions count entries of.
    history: Option<coordinode_core::txn::read_concern::HistoryId>,
}

impl QueryCursor for RoutedCursor {
    fn columns(&self) -> Vec<String> {
        self.rows.columns().to_vec()
    }

    fn next_batch(&mut self, max: usize) -> Result<Vec<Vec<Value>>, EngineError> {
        let runtime = tokio::runtime::Handle::try_current().map_err(|e| {
            EngineError::internal(format!("no runtime to read another member's rows on: {e}"))
        })?;
        let (rows, cancel) = (&mut self.rows, &self.cancel);
        runtime.block_on(async {
            tokio::select! {
                biased;
                () = cancel.thrown() => Err(engine_error(DatabaseError::Budget(
                    coordinode_core::budget::BudgetStop::Cancelled,
                ))),
                read = rows.next_rows(max) => read.map_err(engine_error),
            }
        })
    }

    fn stats(&self) -> SessionStats {
        let Some(stats) = self.rows.stats() else {
            return SessionStats::default();
        };
        SessionStats {
            nodes_created: stats.nodes_created,
            nodes_deleted: stats.nodes_deleted,
            edges_created: stats.edges_created,
            edges_deleted: stats.edges_deleted,
            properties_set: stats.properties_set,
            // Built as on the local path; the leader that ran it counts its
            // entries in this member's history.
            receipt: crate::services::causal::receipt(
                (stats.commit_ts > 0).then_some(stats.commit_ts),
                (stats.applied_index > 0).then_some(stats.applied_index),
                (stats.read_ts > 0).then_some(stats.read_ts),
                self.history,
            ),
            // As the executing member reports it, for a statement of its own:
            // a read forwarded to a follower is not the leader's.
            served_by_leader: self.led && stats.served_by_leader,
            commit_ts: stats.commit_ts,
            read_as_of_ts: stats.read_as_of_ts,
            ..SessionStats::default()
        }
    }

    fn reads(&self) -> bool {
        self.reads
    }
}

/// A cursor over a fully-materialized result, paged out by `next_batch`.
struct MaterializedCursor {
    columns: Vec<String>,
    /// The rows not yet paged out, moved out batch by batch.
    rows: std::vec::IntoIter<Vec<Value>>,
    stats: SessionStats,
    /// The statement only reads, as its plan said before it ran.
    reads: bool,
}

impl MaterializedCursor {
    fn take(&mut self, max: usize) -> Vec<Vec<Value>> {
        self.rows.by_ref().take(max).collect()
    }
}

impl QueryCursor for MaterializedCursor {
    fn columns(&self) -> Vec<String> {
        self.columns.clone()
    }

    fn next_batch(&mut self, max: usize) -> Result<Vec<Vec<Value>>, EngineError> {
        Ok(self.take(max))
    }

    fn ready(&mut self, max: usize) -> coordinode_session::Ready {
        // Every row is in memory: the next batch, or the end, is known here.
        let batch = self.take(max);
        if batch.is_empty() {
            coordinode_session::Ready::End
        } else {
            coordinode_session::Ready::Rows(batch)
        }
    }

    fn stats(&self) -> SessionStats {
        self.stats.clone()
    }

    fn reads(&self) -> bool {
        self.reads
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
