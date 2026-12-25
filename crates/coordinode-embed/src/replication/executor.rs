//! What a member does with a command once it is the one to run it: the
//! library's [`CommandExecutor`] for an embedded member, and the steps a
//! server's executor shares with it.
//!
//! A command of a transaction, a transaction's begin, commit and rollback,
//! and a call on operation records run the same way on every member. Only
//! the autonomous statement differs between consumers: a server records it
//! for its advisor and metrics, an embedded member runs it as it is.

use std::collections::HashMap;

use coordinode_core::budget::CancelFlag;
use coordinode_core::graph::types::Value;
use coordinode_core::txn::command::ActingContext;
use coordinode_core::txn::read_concern::Readiness;
use coordinode_core::txn::transaction::CommitReceipt;
use coordinode_query::advisor::source::SourceContext;
use coordinode_query::executor::row::Row;
use coordinode_query::executor::runner::WriteStats;
use coordinode_raft::read_fence::ReadPreference;
use parking_lot::RwLock;

use super::admission::{Admission, Admitted, Admitter, ReadForward, Requested, Submitted};
use super::routing::{
    AnswerWriter, CommandExecutor, PreparedRouted, RoutedAnswer, RoutedBegin, RoutedCommit,
    RoutedOperationAnswer, RoutedOperationCall, RoutedPreparing, RoutedRollback, RoutedSettings,
    RoutedStatement, RoutedStats, RoutedWait,
};
use crate::db::{
    AdmittedRun, CommitOptions, CypherResult, RollbackOptions, StatementOptions, TransactionOptions,
};
use crate::{Database, DatabaseError, StatementCalls};

/// The column header and the rows in column order: the keys of the first row
/// (every row has the same), and a missing value as `Null` so each row is as
/// wide as the header. No rows have no columns.
pub fn columns_and_values(rows: &[Row]) -> (Vec<String>, Vec<Vec<Value>>) {
    let columns: Vec<String> = rows
        .first()
        .map(|r| r.keys().cloned().collect())
        .unwrap_or_default();
    let values = rows
        .iter()
        .map(|row| {
            columns
                .iter()
                .map(|col| row.get(col).cloned().unwrap_or(Value::Null))
                .collect()
        })
        .collect();
    (columns, values)
}

/// Write `rows` to `answer`: the keys of the first row as the columns, then
/// every row in that order, a missing value as `Null`. Stops once the answer
/// wants no more.
pub fn write_rows(rows: &[Row], answer: &mut AnswerWriter) {
    let columns: Vec<String> = rows
        .first()
        .map(|r| r.keys().cloned().collect())
        .unwrap_or_default();
    if !answer.columns(&columns) {
        return;
    }
    let mut values = Vec::with_capacity(columns.len());
    for row in rows {
        values.clear();
        values.extend(
            columns
                .iter()
                .map(|col| row.get(col).cloned().unwrap_or(Value::Null)),
        );
        if !answer.row(&values) {
            return;
        }
    }
}

/// The statistics of an autonomous statement `admitted` ran and that wrote
/// `ws`.
pub fn stats(ws: &WriteStats, admitted: &Admitted) -> RoutedStats {
    RoutedStats {
        nodes_created: ws.nodes_created as i64,
        nodes_deleted: ws.nodes_deleted as i64,
        edges_created: ws.edges_created as i64,
        edges_deleted: ws.edges_deleted as i64,
        properties_set: ws.properties_set as i64,
        applied_index: ws.applied_index.unwrap_or(0),
        commit_ts: ws.commit_ts.unwrap_or(0),
        read_index: admitted.applied_index,
        read_as_of_ts: admitted.read_as_of_ts,
        read_ts: ws.read_ts.unwrap_or(0),
        served_by_leader: admitted.served_by_leader,
    }
}

/// The answer of an autonomous statement `admitted` ran with `result`.
pub fn answer(result: &CypherResult, admitted: &Admitted) -> RoutedAnswer {
    let (columns, rows) = columns_and_values(&result.rows);
    RoutedAnswer {
        columns,
        rows,
        stats: stats(&result.write_stats, admitted),
    }
}

/// Storage keys scanned per page of an answer read page by page.
const ANSWER_PAGE: usize = 1024;

/// Answer `admitted`'s read `query`, which
/// [`Database::keyset_pageable`] accepts, page by page into `answer`: every
/// page reads the snapshot the first one pinned, and the database is locked
/// only while a page is read, never while a page waits for the ingress, so a
/// result of any size takes one page of memory here. A read answered to its
/// end is recorded for the advisor once, at `source`; one the client stopped
/// taking is not.
///
/// # Errors
///
/// What a page failed with, the statement's own memory limit, deadline and
/// cancellation included: its pages share the one budget it was admitted
/// with.
pub fn write_paged(
    database: &RwLock<Database>,
    actor: &ActingContext,
    query: &str,
    params: Option<HashMap<String, Value>>,
    source: Option<&SourceContext>,
    admitted: &Admitted,
    answer: &mut AnswerWriter,
) -> Result<RoutedStats, DatabaseError> {
    let mut read_ts = admitted.read_concern.at_timestamp;
    let mut resume = None;
    let mut columns: Option<Vec<String>> = None;
    let mut values = Vec::new();
    // Recorded for the advisor once, at its end, as its first page names it;
    // `busy` is the pages' engine time.
    let mut advice = None;
    let mut busy = std::time::Duration::ZERO;
    // The statement's one budget for all its pages: its memory limit, its
    // deadline and its cancel, as when it runs in one call.
    let budget = database.read().statement_budget(&admitted.options())?;
    // A read's rows wait for the ingress no longer than its end.
    answer.read_until(admitted.deadline);
    loop {
        // The paging call takes the parameters by value for every page.
        let started = std::time::Instant::now();
        let mut page = database.read().execute_cypher_paged_as(
            Some(actor),
            query,
            params.clone(),
            read_ts,
            admitted.read_concern.after_ts,
            resume.take(),
            ANSWER_PAGE,
            Some(std::sync::Arc::clone(&budget)),
        )?;
        busy += started.elapsed();
        read_ts = Some(page.read_ts);
        if page.advice.is_some() {
            advice = page.advice.take();
        }
        if columns.is_none()
            && let Some(first) = page.rows.first()
        {
            let names: Vec<String> = first.keys().cloned().collect();
            if !answer.columns(&names) {
                return Ok(stats(&page.write_stats, admitted));
            }
            columns = Some(names);
        }
        if let Some(columns) = &columns {
            for row in &page.rows {
                values.clear();
                values.extend(
                    columns
                        .iter()
                        .map(|col| row.get(col).cloned().unwrap_or(Value::Null)),
                );
                if !answer.row(&values) {
                    return Ok(stats(&page.write_stats, admitted));
                }
            }
        }
        if page.exhausted {
            if let Some(advice) = advice {
                database.read().record_cursor(advice, busy, source);
            }
            return Ok(stats(&page.write_stats, admitted));
        }
        resume = page.last_key;
    }
}

/// The settings a statement routed from here runs under: what the statement
/// and its session named. A setting neither named is the executing member's
/// to choose, as it would be for a client connected there.
pub fn routed_settings(requested: &Requested) -> RoutedSettings {
    RoutedSettings {
        read_concern: requested.read_concern,
        after_ts: (requested.after_ts > 0).then_some(requested.after_ts),
        after_position: requested.after_position,
        readiness: requested.readiness,
        at_timestamp: (requested.at_timestamp > 0).then_some(requested.at_timestamp),
        write_concern: requested.write_concern,
        vector_consistency: requested.vector_consistency,
        vector_build_wait: requested.vector_build_wait,
        query_memory_limit: requested.query_memory_limit,
        // Routed for leadership: read at the leader.
        read_preference: None,
    }
}

/// The settings a read forwarded because this member is behind its bound
/// runs under at `forward.to`: what it named, its preference, and what is
/// left of its wait, one budget through the hop.
pub fn forwarded_read_settings(requested: &Requested, forward: &ReadForward) -> RoutedSettings {
    RoutedSettings {
        readiness: forward.readiness,
        read_preference: Some(forward.preference),
        ..routed_settings(requested)
    }
}

/// The settings an autonomous statement routed here is admitted with: the
/// ones its ingress resolved, read from the leader unless it was forwarded
/// as a read its ingress was behind for, then where its preference permits.
/// Never routed on. `deadline` is the end of its time on this member,
/// fixed once when it arrived ([`deadline_after`] of what it carried).
pub fn routed_requested(
    statement: &RoutedStatement,
    cancel: &CancelFlag,
    deadline: Option<std::time::Instant>,
) -> Requested {
    let settings = &statement.settings;
    Requested {
        read_concern: settings.read_concern,
        after_ts: settings.after_ts.unwrap_or(0),
        after_position: settings.after_position,
        readiness: settings.readiness,
        at_timestamp: settings.at_timestamp.unwrap_or(0),
        read_preference: Some(settings.read_preference.unwrap_or(ReadPreference::Primary)),
        write_concern: settings.write_concern,
        vector_consistency: settings.vector_consistency,
        vector_build_wait: settings.vector_build_wait,
        query_memory_limit: settings.query_memory_limit,
        deadline,
        // What is left of its time came with it as its deadline.
        statement_timeout: Some(coordinode_core::txn::command::StatementTimeout::Unlimited),
        cancel: Some(cancel.clone()),
        operation: statement.operation,
    }
}

/// The instant `left` from now; a span past what the clock can name bounds
/// nothing. A routed command takes it once, when it arrives, and every stage
/// of its run here ends by that one instant.
pub fn deadline_after(left: Option<std::time::Duration>) -> Option<std::time::Instant> {
    left.and_then(|left| std::time::Instant::now().checked_add(left))
}

/// Run a statement of a transaction this member holds: it reads at the
/// transaction's pinned snapshot and buffers its writes, with no fence and no
/// commit of its own.
///
/// # Errors
///
/// What the statement failed with; a transaction this member does not hold
/// is not found. It and its transaction's start end by `deadline`.
pub fn run_in_transaction(
    database: &RwLock<Database>,
    statement: RoutedStatement,
    cancel: &CancelFlag,
    deadline: Option<std::time::Instant>,
) -> Result<RoutedAnswer, DatabaseError> {
    let rows = rows_in_transaction(database, statement, cancel, deadline)?;
    let (columns, rows) = columns_and_values(&rows);
    Ok(RoutedAnswer {
        columns,
        rows,
        stats: RoutedStats::default(),
    })
}

/// [`run_in_transaction`] writing its rows to `answer`, the database
/// unlocked by then: a statement of a transaction runs to its end first,
/// because its writes are buffered with the transaction.
///
/// # Errors
///
/// As [`run_in_transaction`].
pub fn write_in_transaction(
    database: &RwLock<Database>,
    statement: RoutedStatement,
    cancel: &CancelFlag,
    answer: &mut AnswerWriter,
    deadline: Option<std::time::Instant>,
) -> Result<RoutedStats, DatabaseError> {
    let rows = rows_in_transaction(database, statement, cancel, deadline)?;
    write_rows(&rows, answer);
    Ok(RoutedStats::default())
}

fn rows_in_transaction(
    database: &RwLock<Database>,
    statement: RoutedStatement,
    cancel: &CancelFlag,
    deadline: Option<std::time::Instant>,
) -> Result<Vec<Row>, DatabaseError> {
    let RoutedStatement {
        namespace,
        actor,
        query,
        params,
        settings,
        transaction,
        start,
        for_update,
        ..
    } = statement;
    let Some(id) = transaction else {
        return Err(DatabaseError::Other(
            "a statement outside a transaction is not run as one".to_owned(),
        ));
    };
    // The first statement opens the transaction it runs in; a start naming
    // an open ID is refused before the statement runs.
    if let Some(start) = start {
        begin(
            &database.read(),
            RoutedBegin::new(namespace, id, actor.clone(), start),
            deadline,
            Some(cancel),
        )?;
    }
    let options = StatementOptions {
        vector_consistency: settings.vector_consistency,
        vector_build_wait: settings.vector_build_wait,
        query_memory_limit: settings.query_memory_limit,
        deadline,
        cancel: Some(cancel.clone()),
        actor: Some(actor),
        for_update,
        ..StatementOptions::default()
    };
    let params = (!params.is_empty()).then_some(params);
    StatementCalls::sharing(database, deadline).execute_in_transaction(id, &query, params, &options)
}

/// Open a transaction under the ID the client drew, its start ending by
/// `deadline`.
///
/// # Errors
///
/// Why the transaction was not opened: this member does not lead, the ID is
/// taken, the settings are refused.
pub fn begin(
    db: &Database,
    begin: RoutedBegin,
    deadline: Option<std::time::Instant>,
    cancel: Option<&CancelFlag>,
) -> Result<(), DatabaseError> {
    // A routed start reaches a replicated member, whose wait ran in its read
    // fence; what is left is the moment a commit of the bound's prefix is
    // applied before its writer withdraws it. An ordinary start waits that
    // out within its deadline; with none it only checks, the fence having
    // waited already, and never holds the thread without an end.
    let readiness = match (begin.readiness, deadline) {
        (Readiness::Await, None) => Readiness::Immediate,
        (readiness, _) => readiness,
    };
    db.begin_transaction_as(
        begin.transaction,
        &TransactionOptions {
            actor: Some(begin.actor),
            read_concern: begin.read_concern,
            write_concern: begin.write_concern,
            timeout_outcome: begin.timeout_outcome,
            operation: begin.operation,
            after_ts: begin.after_ts,
            readiness,
            deadline,
            cancel: cancel.cloned(),
        },
    )
}

/// Commit a transaction this member holds, its waits ending by `deadline`,
/// fixed when the commit arrived, and when `cancel` is thrown.
///
/// # Errors
///
/// What the commit failed with.
pub fn commit(
    database: &RwLock<Database>,
    commit: RoutedCommit,
    cancel: &CancelFlag,
    deadline: Option<std::time::Instant>,
) -> Result<CommitReceipt, DatabaseError> {
    StatementCalls::sharing(database, deadline).commit_transaction(
        commit.transaction,
        &CommitOptions {
            operation: commit.operation.as_ref(),
            actor: Some(&commit.actor),
            expect: &commit.expect,
            overlap_wait: commit.overlap_wait,
            // Counted from the fixed end at the call itself: whatever the
            // queue before it spent is gone from it already.
            deadline: deadline
                .map(|until| until.saturating_duration_since(std::time::Instant::now())),
            cancel: Some(cancel),
        },
    )
}

/// Roll back a transaction this member holds.
///
/// # Errors
///
/// Why the rollback was refused.
pub fn rollback(
    database: &RwLock<Database>,
    rollback: RoutedRollback,
) -> Result<(), DatabaseError> {
    StatementCalls::sharing(database, None).rollback_transaction(
        rollback.transaction,
        &RollbackOptions {
            actor: Some(&rollback.actor),
        },
    )
}

/// Carry out `call` on `db`'s operation records, acting for `actor`: what a
/// member does with the call whether its client reached it or another member
/// passed it here. A principal reaches only the issuers it owns.
///
/// # Errors
///
/// What the database refused the call with; a member that does not lead
/// refuses every call that changes the records.
pub fn run_operation(
    db: &Database,
    actor: &ActingContext,
    call: RoutedOperationCall,
) -> Result<RoutedOperationAnswer, DatabaseError> {
    Ok(match call {
        RoutedOperationCall::Enroll(issuer) => {
            let enrolled = db.enroll_issuer_as(actor, issuer)?;
            RoutedOperationAnswer::Enrolled {
                incarnation: enrolled.incarnation(),
                next_sequence: enrolled.next_sequence(),
                deployment: enrolled.deployment(),
            }
        }
        RoutedOperationCall::Resolve(descriptor, resolve) => {
            RoutedOperationAnswer::Outcome(db.resolve_operation_as(actor, &descriptor, resolve)?)
        }
        RoutedOperationCall::Acknowledge(descriptors) => {
            for descriptor in &descriptors {
                db.acknowledge_operation_as(actor, descriptor)?;
            }
            RoutedOperationAnswer::Done
        }
        RoutedOperationCall::Retire(below) => {
            db.retire_operations_as(actor, &below)?;
            RoutedOperationAnswer::Done
        }
    })
}

/// Run an admitted autonomous statement on `database`, acting for `actor`, and
/// answer with its result, or hand back its parameters when it must be
/// admitted again.
///
/// # Errors
///
/// What the statement failed with.
pub fn run_admitted(
    database: &RwLock<Database>,
    actor: &ActingContext,
    query: &str,
    params: HashMap<String, Value>,
    source: Option<&coordinode_query::advisor::source::SourceContext>,
    admitted: &Admitted,
) -> Result<AdmittedRun<RoutedAnswer, HashMap<String, Value>>, DatabaseError> {
    let params = (!params.is_empty()).then_some(params);
    let ran = StatementCalls::sharing(database, admitted.deadline).execute_admitted(
        query,
        params,
        source,
        &acting(admitted, actor),
    )?;
    Ok(match ran {
        AdmittedRun::Done(result) => AdmittedRun::Done(answer(&result, admitted)),
        AdmittedRun::AdmitAgain(params) => AdmittedRun::AdmitAgain(params.unwrap_or_default()),
    })
}

/// The settings `admitted` runs under, acting for `actor`: every commit of
/// the statement names that principal and is applied only where it holds
/// the rights.
fn acting(admitted: &Admitted, actor: &ActingContext) -> StatementOptions {
    StatementOptions {
        actor: Some(actor.clone()),
        ..admitted.options()
    }
}

/// Run the routed autonomous `statement` this member admitted, writing its
/// rows to `answer`: a read that pages is answered page by page
/// ([`write_paged`]), any other statement runs to its end and its rows are
/// written with the database unlocked. A statement that must be admitted
/// again is handed back whole, with nothing written.
///
/// # Errors
///
/// What the statement failed with.
fn write_admitted(
    database: &RwLock<Database>,
    mut statement: RoutedStatement,
    admitted: &Admitted,
    answer: &mut AnswerWriter,
) -> Result<AdmittedRun<RoutedStats, RoutedStatement>, DatabaseError> {
    let params = std::mem::take(&mut statement.params);
    let params = (!params.is_empty()).then_some(params);
    let (actor, query) = (&statement.actor, statement.query.as_str());
    let source = statement.source.as_ref();
    if database.read().keyset_pageable(query) {
        return write_paged(database, actor, query, params, source, admitted, answer)
            .map(AdmittedRun::Done);
    }
    let ran = StatementCalls::sharing(database, admitted.deadline).execute_admitted(
        query,
        params,
        source,
        &acting(admitted, actor),
    )?;
    let result = match ran {
        AdmittedRun::Done(result) => result,
        AdmittedRun::AdmitAgain(params) => {
            statement.params = params.unwrap_or_default();
            return Ok(AdmittedRun::AdmitAgain(statement));
        }
    };
    // A read's rows wait for the ingress no longer than its end. A write's
    // outcome reaches it whole.
    if !admitted.writes {
        answer.read_until(admitted.deadline);
    }
    write_rows(&result.rows, answer);
    Ok(AdmittedRun::Done(stats(&result.write_stats, admitted)))
}

/// The admission of a statement routed here, which needs this member to lead
/// and is never routed on: run here.
///
/// # Errors
///
/// [`DatabaseError::NotLeader`] naming the member it would go to.
pub fn admitted_here(admission: Admission) -> Result<Box<Admitted>, DatabaseError> {
    match admission {
        Admission::Run(admitted) => Ok(admitted),
        // An admission that may not route on never asks to.
        Admission::Forward(leader) | Admission::ForwardRead(ReadForward { to: leader, .. }) => {
            Err(DatabaseError::NotLeader {
                leader_id: Some(leader),
            })
        }
    }
}

/// Runs the commands other members route to an embedded member, on the path
/// the member's own host calls take: the same checks, fence and refusals.
pub struct MemberCommandExecutor {
    admitter: Admitter,
    runtime: tokio::runtime::Handle,
}

impl MemberCommandExecutor {
    /// An executor over `admitter`, fencing reads on `runtime`.
    pub fn new(admitter: Admitter, runtime: tokio::runtime::Handle) -> Self {
        Self { admitter, runtime }
    }
}

impl CommandExecutor for MemberCommandExecutor {
    fn execute(
        &self,
        statement: RoutedStatement,
        cancel: &CancelFlag,
        answer: &mut AnswerWriter,
        deadline: Option<std::time::Instant>,
    ) -> Result<RoutedStats, DatabaseError> {
        if statement.transaction.is_some() {
            if let Some(start) = &statement.start {
                self.runtime.block_on(self.admitter.await_start_bound(
                    start.after_ts,
                    start.read_concern,
                    start.readiness,
                    deadline,
                    Some(cancel),
                ))?;
            }
            return write_in_transaction(
                self.admitter.database()?,
                statement,
                cancel,
                answer,
                deadline,
            );
        }
        let requested = routed_requested(&statement, cancel, deadline);
        let mut statement = statement;
        loop {
            let fenced = admitted_here(self.runtime.block_on(self.admitter.admit(
                Submitted::new(&statement.query, &|name| {
                    statement.params.get(name).cloned()
                }),
                &requested,
                true,
            ))?)?;
            match write_admitted(self.admitter.database()?, statement, &fenced, answer)? {
                AdmittedRun::Done(stats) => return Ok(stats),
                AdmittedRun::AdmitAgain(back) => statement = back,
            }
        }
    }

    fn begin(&self, call: RoutedBegin, cancel: &CancelFlag) -> Result<(), DatabaseError> {
        // The caller's deadline and cancel end the start's wait and the start
        // itself.
        let deadline = call.deadline;
        self.runtime.block_on(self.admitter.await_start_bound(
            call.after_ts,
            call.read_concern,
            call.readiness,
            deadline,
            Some(cancel),
        ))?;
        begin(
            &self.admitter.database()?.read(),
            call,
            deadline,
            Some(cancel),
        )
    }

    fn commit(
        &self,
        call: RoutedCommit,
        cancel: &CancelFlag,
        deadline: Option<std::time::Instant>,
    ) -> Result<CommitReceipt, DatabaseError> {
        commit(self.admitter.database()?, call, cancel, deadline)
    }

    fn rollback(&self, call: RoutedRollback) -> Result<(), DatabaseError> {
        rollback(self.admitter.database()?, call)
    }

    fn operation(
        &self,
        actor: ActingContext,
        call: RoutedOperationCall,
    ) -> Result<RoutedOperationAnswer, DatabaseError> {
        run_operation(&self.admitter.database()?.read(), &actor, call)
    }

    fn prepare(
        &self,
        slot: &mut Option<RoutedStatement>,
        cancel: &CancelFlag,
        deadline: Option<std::time::Instant>,
    ) -> Option<RoutedPreparing> {
        let admitter = self.admitter.clone();
        let cancel = cancel.clone();
        if slot.as_ref()?.transaction.is_some() {
            // A transaction's first statement waits here for its start's
            // causal bound, or the closed bound its view stands on, which
            // the start then meets at once.
            let waits = slot
                .as_ref()?
                .start
                .as_ref()
                .is_some_and(|start| admitter.start_waits(start.after_ts));
            if !waits {
                return None;
            }
            let statement = slot.take()?;
            return Some(Box::pin(async move {
                if let Some(start) = &statement.start {
                    admitter
                        .await_start_bound(
                            start.after_ts,
                            start.read_concern,
                            start.readiness,
                            deadline,
                            Some(&cancel),
                        )
                        .await?;
                }
                Ok(Box::new(MemberStarted {
                    admitter,
                    statement,
                    cancel,
                    deadline,
                }) as Box<dyn PreparedRouted>)
            }));
        }
        let statement = slot.take()?;
        Some(Box::pin(async move {
            let requested = routed_requested(&statement, &cancel, deadline);
            let fenced = admitted_here(
                admitter
                    .admit(
                        Submitted::new(&statement.query, &|name| {
                            statement.params.get(name).cloned()
                        }),
                        &requested,
                        true,
                    )
                    .await?,
            )?;
            Ok(Box::new(MemberFenced {
                admitter,
                statement,
                fenced,
            }) as Box<dyn PreparedRouted>)
        }))
    }

    fn prepare_begin(&self, begin: &RoutedBegin, cancel: &CancelFlag) -> Option<RoutedWait> {
        if !self.admitter.start_waits(begin.after_ts) {
            return None;
        }
        let (admitter, cancel) = (self.admitter.clone(), cancel.clone());
        let (after_ts, level, readiness) = (begin.after_ts, begin.read_concern, begin.readiness);
        let deadline = begin.deadline;
        Some(Box::pin(async move {
            admitter
                .await_start_bound(after_ts, level, readiness, deadline, Some(&cancel))
                .await
        }))
    }
}

/// A routed autonomous statement this member fenced on the runtime.
struct MemberFenced {
    admitter: Admitter,
    statement: RoutedStatement,
    fenced: Box<Admitted>,
}

impl PreparedRouted for MemberFenced {
    fn run(
        self: Box<Self>,
        answer: &mut AnswerWriter,
    ) -> Result<AdmittedRun<RoutedStats, RoutedStatement>, DatabaseError> {
        let Self {
            admitter,
            statement,
            fenced,
        } = *self;
        write_admitted(admitter.database()?, statement, &fenced, answer)
    }
}

/// A routed transaction's first statement whose start's causal bound was met
/// on the runtime.
struct MemberStarted {
    admitter: Admitter,
    statement: RoutedStatement,
    cancel: CancelFlag,
    /// The end of its time here, fixed when it arrived: the start's wait
    /// spent from it is not given again to the begin and the statement.
    deadline: Option<std::time::Instant>,
}

impl PreparedRouted for MemberStarted {
    fn run(
        self: Box<Self>,
        answer: &mut AnswerWriter,
    ) -> Result<AdmittedRun<RoutedStats, RoutedStatement>, DatabaseError> {
        let Self {
            admitter,
            statement,
            cancel,
            deadline,
        } = *self;
        write_in_transaction(admitter.database()?, statement, &cancel, answer, deadline)
            .map(AdmittedRun::Done)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
