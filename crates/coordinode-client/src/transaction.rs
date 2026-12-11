//! Interactive transactions on the client's session.
//!
//! [`crate::CoordinodeClient::begin`] opens a [`Transaction`] under a random
//! ID the client draws. Its statements run in the order they are sent, read
//! the transaction's view, and return their rows before anything is decided.
//! [`Transaction::commit`] applies it, optionally only while given nodes are
//! still at given versions; [`Transaction::rollback`] discards it.
//!
//! A transaction dropped before its commit was sent asks the server to roll
//! it back. That request, like a lost connection, proves nothing: the server
//! also ends a transaction left idle. Once a commit may have been submitted,
//! the transaction's outcome is its operation's: a commit whose answer is lost
//! fails with [`ClientError::OutcomeUnknown`] carrying the reference, which
//! [`crate::CoordinodeClient::resolve_operation`] resolves on any connection.

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::HashMap;
use std::panic::Location;
use std::sync::Arc;
use std::time::Duration;

use crate::error::{ClientError, Reason};
use crate::operation::OperationRef;
use crate::proto::session::server_frame;
use crate::proto::session::{Begin, Commit, Execute, ExpectedNodeVersion, Rollback, client_frame};
use crate::session::SessionLink;
use crate::{CausalToken, Row, Value, value};

/// A condition a commit holds to: the node is still at `version`, or, for
/// [`Expect::absent`], does not exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Expect {
    node_id: u64,
    version: Option<u64>,
}

impl Expect {
    /// Commit only while node `node_id` is at `version`, the version a read
    /// returned ([`crate::CoordinodeClient::node_version`]).
    pub fn version(node_id: u64, version: u64) -> Self {
        Self {
            node_id,
            version: Some(version),
        }
    }

    /// Commit only while node `node_id` does not exist.
    pub fn absent(node_id: u64) -> Self {
        Self {
            node_id,
            version: None,
        }
    }

    fn to_proto(self) -> ExpectedNodeVersion {
        ExpectedNodeVersion {
            node_id: self.node_id,
            version: self.version,
        }
    }
}

/// How a commit is made.
#[derive(Debug, Clone, Default)]
pub struct CommitOptions {
    /// The operation the commit carries out, so it takes effect at most once
    /// and its outcome is resolvable after a lost answer. Absent, the
    /// operation the transaction began under, if any. A commit with neither
    /// cannot be resolved after a lost answer.
    pub operation: Option<OperationRef>,
    /// Conditions checked when the transaction commits; a mismatch refuses
    /// the whole transaction with [`Reason::RevisionMismatch`].
    pub expect: Vec<Expect>,
    /// How long the commit waits for commits already being written on its
    /// keys instead of being refused by them; within the statement's time.
    pub overlap_wait: Option<Duration>,
}

/// What a commit reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Committed {
    /// The commit timestamp: the version every node the transaction wrote is
    /// at now, and the causal token of what follows. A transaction that wrote
    /// nothing reports what its view saw instead, a point every member can
    /// reach, so the session reads on after it.
    pub commit_ts: u64,
    /// The operation the commit carried out, when it named one.
    pub operation: Option<OperationRef>,
}

impl Committed {
    /// The commit's causal token, for a read that must see it.
    pub fn token(&self) -> CausalToken {
        CausalToken::from(self.commit_ts)
    }
}

/// Options for [`crate::CoordinodeClient::begin_with`].
#[derive(Debug, Clone, Default)]
pub struct BeginOptions {
    /// The operation the transaction carries out, which its commit binds.
    /// Required by a server whose idle transactions commit on expiry.
    pub operation: Option<OperationRef>,
    /// A causal bound: the transaction reads a view that holds every commit
    /// at or below this token (a write's receipt, a commit's
    /// [`Committed::token`], a causal read's token), waiting for it like a
    /// causal read. Without it the transaction may read an older closed
    /// view. The bound is raised on the client's session, which becomes
    /// causal: later statements of the session that name no read concern of
    /// their own read at MAJORITY at or after it too; a session's bound only
    /// rises.
    pub after: Option<CausalToken>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Statements may run.
    Open,
    /// A statement failed, so the server ended the transaction; only a
    /// rollback is left to send.
    Failed,
    /// A commit or rollback was sent.
    Ended,
}

/// The client's settings a transaction's commands carry, as the builder named
/// them, so they hold there as on an autonomous statement.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Settings {
    /// Each statement's time, as the wire names it; `None` leaves it to the
    /// session and the server.
    pub(crate) statement_timeout_ms: Option<u64>,
    /// What the transaction's start does while its causal bound is not met:
    /// refuse at once, or (unspecified) wait within the first statement's
    /// time.
    pub(crate) readiness: crate::proto::replication::Readiness,
}

/// One interactive transaction.
///
/// Statements run one at a time in the order sent; a statement that fails
/// ends the transaction on the server, after which only
/// [`Transaction::rollback`] is accepted here. Dropping it before its commit
/// was sent sends a rollback without waiting.
pub struct Transaction {
    link: Arc<SessionLink>,
    txid: [u8; 16],
    operation: Option<OperationRef>,
    state: State,
    source_tracking: bool,
    /// The causal session of the client that opened it: the commit's
    /// timestamp joins it.
    causal: Arc<AtomicU64>,
    settings: Settings,
}

impl std::fmt::Debug for Transaction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Transaction")
            .field("txid", &self.txid)
            .field("operation", &self.operation)
            .field("state", &self.state)
            .finish_non_exhaustive()
    }
}

/// Rows of one statement buffered before its reader is waited on.
const STATEMENT_BATCHES: usize = 16;

impl Transaction {
    /// Open a transaction on `link`. Nothing is answered for a Begin the
    /// server accepts; one it refuses is answered on the first command.
    pub(crate) async fn begin(
        link: Arc<SessionLink>,
        options: BeginOptions,
        settings: Settings,
        source_tracking: bool,
        causal: Arc<AtomicU64>,
    ) -> Result<Self, ClientError> {
        let txid = random_txid();
        if let Some(after) = options.after {
            link.raise_causal_floor(after.as_u64(), settings.readiness)
                .await?;
        }
        link.send(
            link.fresh_id(),
            client_frame::Op::Begin(Begin {
                txid: txid.to_vec(),
                operation: options.operation.map(OperationRef::to_proto),
            }),
        )
        .await?;
        Ok(Self {
            link,
            txid,
            operation: options.operation,
            state: State::Open,
            source_tracking,
            causal,
            settings,
        })
    }

    /// The transaction's ID, as the server names it in refusals.
    pub fn id(&self) -> [u8; 16] {
        self.txid
    }

    /// The operation the transaction began under, if any.
    pub fn operation(&self) -> Option<OperationRef> {
        self.operation
    }

    /// Run a statement without parameters inside the transaction.
    ///
    /// # Errors
    ///
    /// As [`Transaction::execute_with_params`].
    #[track_caller]
    pub fn execute(
        &mut self,
        query: impl Into<String>,
    ) -> impl Future<Output = Result<Vec<Row>, ClientError>> + '_ {
        let location = self.source_tracking.then(Location::caller);
        self.run(query.into(), HashMap::new(), location, false)
    }

    /// Run a statement inside the transaction and return its rows. It reads
    /// the transaction's view, its writes included; its writes stay buffered
    /// until the commit.
    ///
    /// # Errors
    ///
    /// The server's refusal ([`ClientError::Server`]), after which the
    /// transaction is ended on the server and only a rollback is accepted;
    /// [`ClientError::SessionClosed`] when the stream ended while the
    /// statement ran, which also ends the transaction; a call on a
    /// transaction already failed or ended.
    #[track_caller]
    pub fn execute_with_params(
        &mut self,
        query: impl Into<String>,
        params: HashMap<String, Value>,
    ) -> impl Future<Output = Result<Vec<Row>, ClientError>> + '_ {
        let location = self.source_tracking.then(Location::caller);
        self.run(query.into(), params, location, false)
    }

    /// Run a statement inside the transaction that reads for update: every
    /// node it reads stays protected until the commit, after its rows are
    /// returned. The commit is then refused with
    /// [`Reason::TransactionConflict`], nothing of the transaction applied,
    /// when another transaction updated or deleted one of those nodes after
    /// the transaction's view, whether before this read or after it. The
    /// version protected is the one this statement saw: no version, timestamp
    /// or lookup before [`crate::CoordinodeClient::begin`] is needed.
    ///
    /// ```no_run
    /// # async fn run(client: &mut coordinode_client::CoordinodeClient) -> Result<(), coordinode_client::ClientError> {
    /// use std::collections::HashMap;
    /// use coordinode_client::{CommitOptions, Value};
    ///
    /// let mut tx = client.begin().await?;
    /// let rows = tx
    ///     .execute_for_update(
    ///         "MATCH (a:Account) WHERE id(a) = $a RETURN a.balance AS b",
    ///         HashMap::from([("a".to_owned(), Value::Int(1))]),
    ///     )
    ///     .await?;
    /// // ... write another node from what was read ...
    /// tx.commit(CommitOptions::default()).await?; // refused if account 1 changed
    /// # let _ = rows; Ok(()) }
    /// ```
    ///
    /// # Errors
    ///
    /// As [`Transaction::execute_with_params`].
    #[track_caller]
    pub fn execute_for_update(
        &mut self,
        query: impl Into<String>,
        params: HashMap<String, Value>,
    ) -> impl Future<Output = Result<Vec<Row>, ClientError>> + '_ {
        let location = self.source_tracking.then(Location::caller);
        self.run(query.into(), params, location, true)
    }

    async fn run(
        &mut self,
        query: String,
        params: HashMap<String, Value>,
        location: Option<&'static Location<'static>>,
        for_update: bool,
    ) -> Result<Vec<Row>, ClientError> {
        if self.state != State::Open {
            return Err(ClientError::InvalidArgument(
                "the transaction ended; only a rollback is accepted".into(),
            ));
        }
        let execute = Execute {
            query,
            parameters: params
                .into_iter()
                .map(|(k, v)| (k, value::to_proto(v)))
                .collect(),
            txid: self.txid.to_vec(),
            source: location.map(crate::source::statement_source),
            // A transaction's statements run under the concerns it began
            // with, and carry no operation of their own; each has the
            // client's statement time.
            read_concern: None,
            write_concern: None,
            read_preference: None,
            operation: None,
            statement_timeout_ms: self.settings.statement_timeout_ms,
            for_update,
        };
        match crate::execute_on_session(&self.link, execute, STATEMENT_BATCHES, None).await {
            Ok((rows, _)) => Ok(rows),
            Err(error) => {
                // Busy: the transaction stays open and the statement can be
                // sent again. Anything else ended it on the server.
                if error.reason() != Some(Reason::TransactionBusy) {
                    self.state = State::Failed;
                }
                Err(error)
            }
        }
    }

    /// Commit the transaction once every statement sent before has run.
    ///
    /// # Errors
    ///
    /// - [`ClientError::Server`]: refused, nothing applied. A
    ///   [`Reason::RevisionMismatch`] names the versions of the node that
    ///   moved; a [`Reason::TransactionConflict`] asks for the whole
    ///   transaction again under a new one.
    /// - [`ClientError::OutcomeUnknown`]: the commit may have been submitted
    ///   and its answer was lost; resolve the operation it carries.
    /// - [`ClientError::OperationSettled`]: the operation settled already.
    /// - [`ClientError::SessionClosed`] for a commit that named no
    ///   operation: its outcome is unknown and cannot be resolved.
    /// - [`ClientError::InvalidArgument`] for a transaction whose statement
    ///   failed; roll it back instead.
    pub async fn commit(mut self, options: CommitOptions) -> Result<Committed, ClientError> {
        if self.state != State::Open {
            return Err(ClientError::InvalidArgument(
                "a statement of the transaction failed; roll it back".into(),
            ));
        }
        let operation = options.operation.or(self.operation);
        let commit = Commit {
            txid: self.txid.to_vec(),
            operation: options.operation.map(OperationRef::to_proto),
            expect: options.expect.into_iter().map(Expect::to_proto).collect(),
            // A wait past the wire's range is the longest the wire names: the
            // statement's time bounds it on the server anyway. Below a
            // millisecond still asks for a wait.
            overlap_wait_ms: options.overlap_wait.map_or(0, |wait| {
                u32::try_from(wait.as_millis()).unwrap_or(u32::MAX).max(1)
            }),
        };
        let (id, mut answers) = self.link.request(1);
        if let Err(closed) = self.link.send(id, client_frame::Op::Commit(commit)).await {
            // Never queued: nothing was submitted, and the server ends the
            // transaction of a lost stream itself.
            self.link.forget(id);
            self.state = State::Ended;
            return Err(closed);
        }
        // From here the commit may be submitted: no rollback on drop.
        self.state = State::Ended;
        // Dropped before its answer, the commit asks to be cancelled, if the
        // queue has room: one still waiting its turn on its keys then stops
        // before it is submitted; otherwise it runs to its end, and its
        // outcome is resolved by its operation.
        let mut unanswered = CancelUnanswered {
            link: &self.link,
            id: Some(id),
        };
        let answer = answers.recv().await;
        unanswered.id = None;
        self.link.forget(id);
        let Some(frame) = answer else {
            return Err(unknown(operation, ClientError::SessionClosed));
        };
        match frame.event {
            Some(server_frame::Event::Committed(committed)) => {
                self.causal.fetch_max(committed.commit_ts, Ordering::AcqRel);
                Ok(Committed {
                    commit_ts: committed.commit_ts,
                    operation,
                })
            }
            Some(server_frame::Event::Error(error)) => {
                let error = ClientError::from(crate::session::error_status(error));
                Err(settle(operation, error))
            }
            other => Err(ClientError::UnexpectedAnswer(format!("{other:?}"))),
        }
    }

    /// Roll the transaction back. The server answers nothing for a rollback,
    /// so success means it was sent; a transaction already ended there is
    /// left as it is.
    ///
    /// # Errors
    ///
    /// [`ClientError::SessionClosed`] when the stream ended first; the
    /// server then ends the transaction itself.
    pub async fn rollback(mut self) -> Result<(), ClientError> {
        self.state = State::Ended;
        self.link
            .send(
                self.link.fresh_id(),
                client_frame::Op::Rollback(Rollback {
                    txid: self.txid.to_vec(),
                }),
            )
            .await
    }
}

impl Drop for Transaction {
    fn drop(&mut self) {
        if self.state == State::Ended {
            return;
        }
        // Early exit before the commit was sent: ask for a rollback without
        // waiting. Not queued (a full or closed stream) leaves it to the
        // server's idle expiry; either way nothing of it is applied.
        let _queued = self.link.try_send(
            self.link.fresh_id(),
            client_frame::Op::Rollback(Rollback {
                txid: self.txid.to_vec(),
            }),
        );
    }
}

/// Sends a Cancel for the request `id` when dropped while it is still set:
/// the caller stopped waiting for the answer.
struct CancelUnanswered<'a> {
    link: &'a SessionLink,
    id: Option<u64>,
}

impl Drop for CancelUnanswered<'_> {
    fn drop(&mut self) {
        let Some(id) = self.id else {
            return;
        };
        self.link.forget(id);
        // Not queued (a full or closed stream): the commit runs to its end,
        // as one whose stream went away does.
        let _queued = self.link.try_send(
            self.link.fresh_id(),
            client_frame::Op::Cancel(crate::proto::session::Cancel {
                target_request_id: id,
            }),
        );
    }
}

/// The error for a commit whose answer did not arrive.
fn unknown(operation: Option<OperationRef>, cause: ClientError) -> ClientError {
    match operation {
        Some(operation) => ClientError::OutcomeUnknown {
            operation,
            cause: Box::new(cause),
        },
        None => cause,
    }
}

/// A refusal of a write carrying `operation`, typed: a settled operation, an
/// outcome the server itself does not know, or a plain refusal.
pub(crate) fn settle(operation: Option<OperationRef>, error: ClientError) -> ClientError {
    let Some(operation) = operation else {
        return error;
    };
    if let ClientError::Server(server) = &error
        && let Some(outcome) = server.settled_outcome()
    {
        return ClientError::OperationSettled {
            operation,
            outcome,
            source: server.clone(),
        };
    }
    if error.outcome_unknown() {
        return ClientError::OutcomeUnknown {
            operation,
            cause: Box::new(error),
        };
    }
    error
}

/// A random version-4 UUID, the transaction's ID.
fn random_txid() -> [u8; 16] {
    let mut id: [u8; 16] = rand::random();
    // RFC 9562 5.4: version 4 in the high nibble of octet 6, variant 10 in
    // the two high bits of octet 8.
    id[6] = (id[6] & 0x0f) | 0x40;
    id[8] = (id[8] & 0x3f) | 0x80;
    id
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests;
