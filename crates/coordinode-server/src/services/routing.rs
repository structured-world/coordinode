//! The commands other members route to this one, run on the path this
//! member's own clients take: the same fence, execution, advisor and
//! refusals, so a client gets the same answer whichever member it reached.

use std::time::Instant;

use coordinode_core::budget::CancelFlag;
use coordinode_core::txn::command::ActingContext;
use coordinode_core::txn::read_concern::Readiness;
use coordinode_core::txn::transaction::CommitReceipt;
use coordinode_embed::DatabaseError;
use coordinode_embed::db::AdmittedRun;
use coordinode_embed::replication::admission::{Submitted, await_write_authority};
use coordinode_embed::replication::executor;
use coordinode_embed::replication::routing::{
    AnswerWriter, CommandExecutor, PreparedRouted, RoutedBegin, RoutedCommit,
    RoutedOperationAnswer, RoutedOperationCall, RoutedPreparing, RoutedPublication, RoutedRollback,
    RoutedStatement, RoutedStats, RoutedWait,
};

use crate::services::statement::{Admitted, StatementExecutor};

/// Runs routed commands through this member's [`StatementExecutor`]. A
/// member serves it to its peers with
/// [`coordinode_embed::replication::Member::add_command_routing`].
///
/// Only an autonomous statement takes the server's own path, which records
/// it for the advisor and the query metrics; every other command runs as an
/// embedded member runs it.
pub struct ServerCommandExecutor {
    executor: StatementExecutor,
}

impl ServerCommandExecutor {
    /// An executor running routed commands through `executor`, the one this
    /// member's own clients are served by.
    pub fn new(executor: StatementExecutor) -> Self {
        Self { executor }
    }

    /// The executor of the namespace a routed command names: it runs there
    /// and nowhere else.
    fn bound(&self, namespace: &str) -> Result<StatementExecutor, DatabaseError> {
        self.executor.in_namespace(Some(namespace))
    }
}

/// Establish a transaction start's causal bound on `bound`, the executor of
/// the namespace the transaction runs in, before its snapshot is pinned,
/// within the command's `deadline` and `cancel`. Called from the blocking
/// pool, where waiting on the runtime is allowed.
fn await_start_bound(
    bound: &StatementExecutor,
    after_ts: Option<u64>,
    level: Option<coordinode_core::txn::read_concern::ReadConcernLevel>,
    readiness: Readiness,
    deadline: Option<Instant>,
    cancel: Option<&CancelFlag>,
) -> Result<(), DatabaseError> {
    if !bound.start_waits(after_ts) {
        return Ok(());
    }
    let runtime = tokio::runtime::Handle::try_current()
        .map_err(|e| DatabaseError::Other(format!("no runtime to fence the start on: {e}")))?;
    runtime.block_on(bound.await_start_bound(after_ts, level, readiness, deadline, cancel))
}

impl CommandExecutor for ServerCommandExecutor {
    fn execute(
        &self,
        statement: RoutedStatement,
        cancel: &CancelFlag,
        answer: &mut AnswerWriter,
        deadline: Option<Instant>,
    ) -> Result<RoutedStats, DatabaseError> {
        let bound = self.bound(&statement.namespace)?;
        if statement.transaction.is_some() {
            if let Some(start) = &statement.start {
                await_start_bound(
                    &bound,
                    start.after_ts,
                    start.read_concern,
                    start.readiness,
                    deadline,
                    Some(cancel),
                )?;
            }
            return executor::write_in_transaction(
                bound.database(),
                statement,
                cancel,
                answer,
                deadline,
            );
        }

        let requested = executor::routed_requested(&statement, cancel, deadline);
        let runtime = tokio::runtime::Handle::try_current()
            .map_err(|e| DatabaseError::Other(format!("no runtime to fence the read on: {e}")))?;
        let mut statement = statement;
        loop {
            let fenced = executor::admitted_here(runtime.block_on(bound.admit(
                Submitted::new(&statement.query, &|name| {
                    statement.params.get(name).cloned()
                }),
                &requested,
                true,
            ))?)?;
            match run_fenced(&bound, statement, &fenced, answer)? {
                AdmittedRun::Done(stats) => return Ok(stats),
                AdmittedRun::AdmitAgain(back) => statement = back,
            }
        }
    }

    fn begin(&self, begin: RoutedBegin, cancel: &CancelFlag) -> Result<(), DatabaseError> {
        let bound = self.bound(&begin.namespace)?;
        // The caller's deadline and cancel end the start's wait and the start
        // itself.
        let deadline = begin.deadline;
        await_start_bound(
            &bound,
            begin.after_ts,
            begin.read_concern,
            begin.readiness,
            deadline,
            Some(cancel),
        )?;
        executor::begin(&bound.database().read(), begin, deadline, Some(cancel))
    }

    fn commit(
        &self,
        commit: RoutedCommit,
        cancel: &CancelFlag,
        deadline: Option<Instant>,
    ) -> Result<CommitReceipt, DatabaseError> {
        executor::commit(
            self.bound(&commit.namespace)?.database(),
            commit,
            cancel,
            deadline,
        )
    }

    fn operation(
        &self,
        actor: ActingContext,
        call: RoutedOperationCall,
    ) -> Result<RoutedOperationAnswer, DatabaseError> {
        // The caller the routed call names: it reaches only its own issuers.
        executor::run_operation(&self.executor.database().read(), &actor, call)
    }

    fn rollback(&self, rollback: RoutedRollback) -> Result<(), DatabaseError> {
        executor::rollback(self.bound(&rollback.namespace)?.database(), rollback)
    }

    fn publish_schema(
        &self,
        publication: RoutedPublication,
        cancel: &CancelFlag,
        deadline: Option<Instant>,
    ) -> Result<Vec<u8>, DatabaseError> {
        // The client's own request, as this member's clients publish: the
        // same decoding, publication, wait and answer, for the caller the
        // routed command names, in its namespace.
        // Its remaining time was fixed into `deadline` when it arrived, so
        // its wait for a free slot is already spent from it.
        let RoutedPublication {
            namespace,
            actor,
            request,
            ..
        } = publication;
        let request: crate::proto::v2::graph::PublishSchemaRequest =
            prost::Message::decode(request.as_slice()).map_err(|e| {
                DatabaseError::Other(format!("a routed publication that does not decode: {e}"))
            })?;
        // The ingress checked the request before it sent it.
        let parsed = crate::services::schema::ParsedPublication::from_proto(request)
            .map_err(|status| DatabaseError::Other(status.message().to_owned()))?;
        // Decided only where the log is led, by this member's own account,
        // as a write is fenced: a member that stopped leading while the
        // publication waited would otherwise answer from its own catalog,
        // finding a package in place it no longer holds the latest of and
        // proposing nothing a commit could refuse. Refused, never routed on.
        let decides = || crate::services::schema::decides_here(Some(&self.executor));
        decides()?;
        let bound = self.bound(&namespace)?;
        let response = crate::services::schema::publish_here(
            bound.database(),
            actor,
            parsed,
            &crate::services::schema::ChangeBounds {
                decides: &decides,
                deadline,
                cancel,
            },
        )?;
        Ok(prost::Message::encode_to_vec(&response))
    }

    fn prepare(
        &self,
        slot: &mut Option<RoutedStatement>,
        cancel: &CancelFlag,
        deadline: Option<Instant>,
    ) -> Option<RoutedPreparing> {
        if !self.executor.needs_fence() {
            return None;
        }
        // A namespace that cannot be resolved leaves the statement to
        // `execute`, which answers with the refusal.
        let executor = self.bound(&slot.as_ref()?.namespace).ok()?;
        let cancel = cancel.clone();
        if slot.as_ref()?.transaction.is_some() {
            // A transaction's first statement waits here for its start's
            // causal bound, or the closed bound its view stands on, which
            // the start then meets at once.
            let waits = slot
                .as_ref()?
                .start
                .as_ref()
                .is_some_and(|start| executor.start_waits(start.after_ts));
            if !waits {
                return None;
            }
            let statement = slot.take()?;
            return Some(Box::pin(async move {
                if let Some(start) = &statement.start {
                    executor
                        .await_start_bound(
                            start.after_ts,
                            start.read_concern,
                            start.readiness,
                            deadline,
                            Some(&cancel),
                        )
                        .await?;
                }
                Ok(Box::new(Started {
                    executor,
                    statement,
                    cancel,
                    deadline,
                }) as Box<dyn PreparedRouted>)
            }));
        }
        let statement = slot.take()?;
        Some(Box::pin(async move {
            let requested = executor::routed_requested(&statement, &cancel, deadline);
            let fenced = executor::admitted_here(
                executor
                    .admit(
                        Submitted::new(&statement.query, &|name| {
                            statement.params.get(name).cloned()
                        }),
                        &requested,
                        true,
                    )
                    .await?,
            )?;
            Ok(Box::new(Fenced {
                executor,
                statement,
                fenced,
            }) as Box<dyn PreparedRouted>)
        }))
    }

    fn prepare_begin(&self, begin: &RoutedBegin, cancel: &CancelFlag) -> Option<RoutedWait> {
        // Whether a start waits depends on the member and the bound alone, so
        // a start that does not wait resolves no namespace here.
        if !self.executor.start_waits(begin.after_ts) {
            return None;
        }
        // A namespace that cannot be resolved leaves the start to `begin`,
        // which answers with the refusal.
        let executor = self.bound(&begin.namespace).ok()?;
        let cancel = cancel.clone();
        let (after_ts, level, readiness) = (begin.after_ts, begin.read_concern, begin.readiness);
        let deadline = begin.deadline;
        Some(Box::pin(async move {
            executor
                .await_start_bound(after_ts, level, readiness, deadline, Some(&cancel))
                .await
        }))
    }

    /// A publication is decided where the log is led, on a catalog that holds
    /// what the leaders before this one published: a member just elected
    /// could otherwise find a package in place, or missing, by its old
    /// catalog, and answer so without proposing anything a commit refuses.
    fn prepare_publication(
        &self,
        cancel: &CancelFlag,
        deadline: Option<Instant>,
    ) -> Option<RoutedWait> {
        let node = std::sync::Arc::clone(self.executor.node()?);
        let cancel = cancel.clone();
        Some(Box::pin(async move {
            await_write_authority(&node, deadline, Some(&cancel)).await
        }))
    }
}

/// A routed autonomous statement fenced on the runtime.
struct Fenced {
    executor: StatementExecutor,
    statement: RoutedStatement,
    fenced: Box<Admitted>,
}

impl PreparedRouted for Fenced {
    fn run(
        self: Box<Self>,
        answer: &mut AnswerWriter,
    ) -> Result<AdmittedRun<RoutedStats, RoutedStatement>, DatabaseError> {
        let Self {
            executor,
            statement,
            fenced,
        } = *self;
        run_fenced(&executor, statement, &fenced, answer)
    }
}

/// A routed transaction's first statement whose start's causal bound was met
/// on the runtime.
struct Started {
    executor: StatementExecutor,
    statement: RoutedStatement,
    cancel: CancelFlag,
    /// The end of its time here, fixed when it arrived: the start's wait
    /// spent from it is not given again to the begin and the statement.
    deadline: Option<Instant>,
}

impl PreparedRouted for Started {
    fn run(
        self: Box<Self>,
        answer: &mut AnswerWriter,
    ) -> Result<AdmittedRun<RoutedStats, RoutedStatement>, DatabaseError> {
        let Self {
            executor,
            statement,
            cancel,
            deadline,
        } = *self;
        executor::write_in_transaction(executor.database(), statement, &cancel, answer, deadline)
            .map(AdmittedRun::Done)
    }
}

/// Run an autonomous statement this member fenced, on the path its own
/// clients' statements take: counted in the query metrics, and recorded for
/// the advisor by the database that runs it, at the client's call site. One
/// that must be admitted again is handed back whole, with nothing written.
fn run_fenced(
    executor: &StatementExecutor,
    mut statement: RoutedStatement,
    fenced: &Admitted,
    answer: &mut AnswerWriter,
) -> Result<AdmittedRun<RoutedStats, RoutedStatement>, DatabaseError> {
    let params = std::mem::take(&mut statement.params);
    let params = (!params.is_empty()).then_some(params);
    let (actor, query) = (&statement.actor, statement.query.as_str());
    let source = statement.source.as_ref();
    let start = Instant::now();
    // A read that pages is answered page by page, as a session here pages
    // it: one page of memory whatever the result size.
    if executor.database().read().keyset_pageable(query) {
        let stats = executor::write_paged(
            executor.database(),
            actor,
            query,
            params,
            source,
            fenced,
            answer,
        );
        executor.observe_query(
            if stats.is_ok() {
                crate::services::statement::QueryKind::Read
            } else {
                crate::services::statement::QueryKind::Failed
            },
            start,
        );
        return stats.map(AdmittedRun::Done);
    }
    let result = match executor.execute_routed(actor, query, params, source, fenced)? {
        AdmittedRun::Done(result) => result,
        AdmittedRun::AdmitAgain(params) => {
            statement.params = params.unwrap_or_default();
            return Ok(AdmittedRun::AdmitAgain(statement));
        }
    };
    executor::write_rows(&result.rows, answer);
    Ok(AdmittedRun::Done(executor::stats(
        &result.write_stats,
        fenced,
    )))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
