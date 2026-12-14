//! The query-engine seam.
//!
//! The session core opens server-side cursors through [`CursorEngine`], an
//! injected handle the transport binding backs with the real query engine. The
//! core never sees the engine's types or the query dialect: it hands the engine
//! opaque query text plus already-decoded parameters and pages the resulting
//! [`QueryCursor`] into neutral events.

use std::collections::HashMap;

use coordinode_core::graph::types::Value;
use coordinode_core::txn::command::{AdmissionSignal, ExpectedVersion, TransactionId};
use coordinode_core::txn::operation::OperationDescriptor;
use coordinode_core::txn::transaction::CommitReceipt;

use crate::types::{ConnectionSettings, ErrorCode, Failure, SessionStats, StatementSource};

/// The transaction a statement runs in, as the session hands it on.
#[derive(Debug, Clone)]
pub struct InTransaction {
    /// The transaction.
    pub id: TransactionId,
    /// Told when the statement has its place in the transaction's order; the
    /// session sends this stream's next command for the transaction then.
    pub admission: AdmissionSignal,
    /// On the transaction's first statement: how it opens. The engine opens
    /// it and runs the statement in it in one step, so a begin costs no
    /// call of its own.
    pub start: Option<TransactionStart>,
    /// The statement reads for update: the node records it reads stay
    /// protected until the transaction commits.
    pub for_update: bool,
}

/// How a transaction opens: the session's settings when its begin arrived,
/// of which the concerns and the timeout outcome become the transaction's
/// for its life, and the client operation its commit carries out.
#[derive(Debug, Clone, PartialEq)]
pub struct TransactionStart {
    /// The session's settings at the begin.
    pub settings: ConnectionSettings,
    /// The client operation the transaction's commit carries out.
    pub operation: Option<OperationDescriptor>,
}

/// How long a commit may wait its turn and what stops it before submission.
#[derive(Debug, Clone, Copy)]
pub struct CommitWait<'a> {
    /// How long the commit waits for commits already being written on its
    /// keys and claims, reserving them meanwhile, instead of being refused
    /// by them; `None` refuses at once. One allowance for both waits.
    pub overlap: Option<std::time::Duration>,
    /// When the commit command's own time ends; its waits end with it.
    pub until: Option<std::time::Instant>,
    /// Thrown by a Cancel naming the commit: stops a commit still waiting,
    /// and nothing of it is applied.
    pub cancel: &'a coordinode_core::budget::CancelFlag,
}

impl<'a> CommitWait<'a> {
    /// A commit that refuses at once on an overlap, with no time limit of
    /// its own, stopped by `cancel`.
    pub fn new(cancel: &'a coordinode_core::budget::CancelFlag) -> Self {
        Self {
            overlap: None,
            until: None,
            cancel,
        }
    }
}

/// One statement as the session hands it to the engine: what
/// [`CursorEngine::open_cursor`] takes, owned, so the engine can admit it on
/// the runtime and run it on the blocking pool afterwards.
#[derive(Debug)]
pub struct StatementCall {
    /// The statement's text, in the engine's dialect.
    pub query: String,
    /// Its parameters, in the engine's value space.
    pub params: HashMap<String, Value>,
    /// The transaction it runs in; `None` for an autonomous statement.
    pub transaction: Option<InTransaction>,
    /// Its own settings over its session's.
    pub settings: ConnectionSettings,
    /// Where in the client's code it was issued.
    pub source: Option<Box<StatementSource>>,
    /// The client operation an autonomous statement carries out.
    pub operation: Option<OperationDescriptor>,
    /// Thrown when the client cancels it.
    pub cancel: coordinode_core::budget::CancelFlag,
    /// When its time runs out, fixed once at its receipt
    /// ([`CursorEngine::statement_deadline`]): its wait for a slot, its run
    /// and its answer all end there. `None` for no limit.
    pub until: Option<std::time::Instant>,
}

/// A statement [`CursorEngine::prepare`] admitted: what is left of it runs
/// on the blocking pool.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not an admitted statement the session can open",
    label = "needs `PreparedStatement`",
    note = "a `CursorEngine` returns one from `prepare`"
)]
pub trait PreparedStatement: Send {
    /// Run the statement, or start paging it, and return its cursor.
    /// Blocking: a write commits here.
    ///
    /// # Errors
    ///
    /// What the statement failed with.
    fn open(self: Box<Self>) -> Result<Box<dyn QueryCursor>, EngineError>;
}

/// What [`CursorEngine::prepare`] returns when it admits a statement itself.
pub type Preparing = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<Box<dyn PreparedStatement>, EngineError>> + Send>,
>;

/// What [`CursorEngine::prepare_begin`] returns when it takes a start on.
pub type BeginReady =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<BeginStep, EngineError>> + Send>>;

/// Where a start [`CursorEngine::prepare_begin`] took on stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BeginStep {
    /// What it waited for is met: [`CursorEngine::begin_transaction`] opens
    /// the transaction next.
    Ready,
    /// The transaction is open: nothing is left of the start.
    Begun,
}

/// An error from the query engine, neutral over the engine implementation. It
/// reaches the client as the request's failure, class and details intact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError(pub Failure);

impl EngineError {
    /// An internal failure with no structured details.
    pub fn internal(message: impl Into<String>) -> Self {
        Self(Failure::internal(message))
    }
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0.message)
    }
}

impl std::error::Error for EngineError {}

/// Opens server-side cursors for the session core.
///
/// The binding injects an implementation backed by the query engine. `query` is
/// opaque dialect text the core does not inspect; `params` are already in the
/// engine's value space; `transaction` is the interactive transaction the
/// statement runs in, `None` for an autonomous (auto-commit) statement. The
/// transaction lives on the leader, not in the session: a session closing
/// leaves it open. `settings` are the statement's
/// own settings over its session's: a field still unset is the engine's
/// default. `source` is where in the client's code the statement was issued.
/// `operation` is the client operation an autonomous statement carries out:
/// its writes take effect at most once, and a retry of one already settled is
/// refused with its outcome. `cancel` is thrown when the client cancels the
/// statement: the engine stops its work at the next check and answers with a
/// cancellation. `until` is when the statement's time runs out, fixed once at
/// its receipt by [`CursorEngine::statement_deadline`].
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot serve a session's statements",
    label = "needs `CursorEngine`",
    note = "the server implements it over the database as `DatabaseCursorEngine`"
)]
pub trait CursorEngine: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    fn open_cursor(
        &self,
        query: &str,
        params: HashMap<String, Value>,
        transaction: Option<&InTransaction>,
        settings: &ConnectionSettings,
        source: Option<&StatementSource>,
        operation: Option<&OperationDescriptor>,
        cancel: &coordinode_core::budget::CancelFlag,
        until: Option<std::time::Instant>,
    ) -> Result<Box<dyn QueryCursor>, EngineError>;

    /// Admit the statement in `call` on the runtime before it runs: whatever
    /// only waits for others (a read fence, a causal bound the statement
    /// allows a wait for) waits here and holds no thread, and the statement's
    /// command slot is all it holds meanwhile. An engine that admits it takes
    /// it out of `call` and returns the admission, whose
    /// [`PreparedStatement::open`] runs what is left on the blocking pool;
    /// one that does not leaves `call` as it is, and the session runs it
    /// through [`Self::open_cursor`] as a whole.
    ///
    /// The returned future fails with the admission's refusal.
    fn prepare(&self, _call: &mut Option<StatementCall>) -> Option<Preparing> {
        None
    }

    /// Take the start of `transaction` with `settings` and `operation` on the
    /// runtime, holding no thread, until `until` (its command's deadline)
    /// passes or `cancel` is thrown: whatever of it only waits for others
    /// (its causal bound, or the whole start where another member opens it)
    /// waits here, and a start that does not finish by then opens nothing,
    /// on the member that holds it too. `None` when nothing of it does; the
    /// session then opens it through [`Self::begin_transaction`], as it does
    /// after [`BeginStep::Ready`].
    fn prepare_begin(
        &self,
        _transaction: TransactionId,
        _settings: &ConnectionSettings,
        _operation: Option<&OperationDescriptor>,
        _until: Option<std::time::Instant>,
        _cancel: &coordinode_core::budget::CancelFlag,
    ) -> Option<BeginReady> {
        None
    }

    /// The change to its session's settings `query` makes, when it is a
    /// dialect's session SET command; `None` for any other statement, and an
    /// error for a SET whose value the setting cannot take, which then
    /// changes nothing. Called for every statement on the session's own
    /// task, so it must be cheap and must not block: a SET takes effect
    /// before the next statement is dispatched, as a Configure does.
    fn session_setting(&self, _query: &str) -> Option<Result<ConnectionSettings, EngineError>> {
        None
    }

    /// Open a new interactive transaction under `transaction`, the ID the
    /// client drew, with `settings`: the session's at the moment, of which
    /// the concerns and the timeout outcome become the transaction's for its
    /// life (a field still unset is the engine's default). `operation` is
    /// the client operation its commit carries out. Subsequent `open_cursor`
    /// calls carrying this ID run inside it, reading its pinned snapshot and
    /// buffering writes until `commit_transaction`. A transaction normally
    /// opens with its first statement ([`InTransaction::start`]); this is
    /// for one whose first command is not a statement. `until` is its
    /// command's deadline and `cancel` the start's: either ends the start at
    /// its next check, and it then opens nothing.
    fn begin_transaction(
        &self,
        transaction: TransactionId,
        settings: &ConnectionSettings,
        operation: Option<&OperationDescriptor>,
        until: Option<std::time::Instant>,
        cancel: &coordinode_core::budget::CancelFlag,
    ) -> Result<(), EngineError>;

    /// Commit an interactive transaction once every command that reached it
    /// before has run, flushing its buffered writes in one proposal and
    /// returning the commit receipt: the HLC commit timestamp plus the
    /// applied Raft index (the causal token; `None` in embedded mode). With
    /// `operation`, the commit carries out that client operation: it takes
    /// effect at most once, and a repeat of one already settled is refused
    /// with its outcome. `expect` names the node versions the caller built
    /// on. `wait` bounds how long the commit waits its turn on keys and
    /// claims held by commits in flight, and what stops it before it is
    /// submitted. `admission` is told when the commit has its place.
    fn commit_transaction(
        &self,
        transaction: TransactionId,
        operation: Option<&OperationDescriptor>,
        expect: &[ExpectedVersion],
        wait: CommitWait<'_>,
        admission: &AdmissionSignal,
    ) -> Result<CommitReceipt, EngineError>;

    /// Roll back an interactive transaction, discarding its buffered writes. No
    /// proposal is emitted (nothing was durable). `admission` is told when
    /// the rollback has its place.
    fn rollback_transaction(
        &self,
        transaction: TransactionId,
        admission: &AdmissionSignal,
    ) -> Result<(), EngineError>;

    /// Abort an interactive transaction whose statement's answer did not
    /// reach its client: the client cannot know what the statement did, and
    /// a statement never runs twice. Later commands for it are told so.
    fn abandon_transaction(&self, transaction: TransactionId) -> Result<(), EngineError>;

    /// The failure of a command refused because the member, or its session,
    /// runs as many commands as it takes and has no room left for more to
    /// wait: nothing of it ran, and it may be sent again. A binding answers
    /// with its own structured details.
    fn busy(&self) -> Failure {
        Failure::new(
            ErrorCode::ResourceExhausted,
            "the member runs as many commands as it takes; this one did not run, retry it shortly",
        )
    }

    /// When a command received at `received` under `settings` runs out of
    /// time: its statement timeout counted from its receipt, a setting
    /// still unset being the engine's default; `None` for no limit. A
    /// command waiting for a slot waits no longer than this.
    fn statement_deadline(
        &self,
        received: std::time::Instant,
        settings: &ConnectionSettings,
    ) -> Option<std::time::Instant> {
        settings
            .statement_timeout
            .and_then(|timeout| timeout.limit())
            .and_then(|limit| received.checked_add(limit))
    }

    /// The failure of a command whose time ran out before a slot came free
    /// for it: nothing of it ran. A binding answers with its own structured
    /// details.
    fn timed_out(&self) -> Failure {
        Failure::new(
            ErrorCode::DeadlineExceeded,
            "the statement ran out of time waiting for a command slot; it did not run",
        )
    }
}

/// A live server-side cursor: a column header plus paged row batches.
///
/// The cursor pins its read snapshot for its whole life; the session pulls
/// batches until one comes back empty (exhausted), then reads [`Self::stats`].
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a result cursor the session can page",
    label = "needs `QueryCursor`",
    note = "a `CursorEngine` returns one from `open_cursor`"
)]
pub trait QueryCursor: Send {
    /// Result column names, in result order. Available before the first batch.
    fn columns(&self) -> Vec<String>;

    /// Pull up to `max` more rows. An empty batch means the cursor is exhausted.
    fn next_batch(&mut self, max: usize) -> Result<Vec<Vec<Value>>, EngineError>;

    /// What the cursor can answer without blocking: the next batch
    /// [`Self::next_batch`] would return when it already holds those rows in
    /// memory, or its end when it knows it is exhausted. Called on the async
    /// runtime, so it never reads storage or the network; a cursor that cannot
    /// tell without doing so answers [`Ready::Pull`], the default.
    fn ready(&mut self, _max: usize) -> Ready {
        Ready::Pull
    }

    /// Final statistics for the statement, valid once the cursor is exhausted.
    fn stats(&self) -> SessionStats;

    /// Whether the statement only reads, as its plan said before it ran: its
    /// answer then ends with its time, like any of its waits. `false` for a
    /// write, whose outcome reaches its client whole, and whenever the cursor
    /// cannot tell.
    fn reads(&self) -> bool {
        false
    }

    /// The answer is settled: every row went to its client and nothing cuts
    /// it any more. A statement of a transaction holds the transaction's turn
    /// until then, so a command pipelined behind it, a commit included, runs
    /// only after its answer is whole; a cursor dropped unsettled leaves its
    /// transaction abandoned. Called on the async runtime: a cursor that
    /// must hear from another member returns the wait rather than blocking.
    fn settle(&mut self) -> Settling<'_> {
        Settling::Done(Ok(()))
    }
}

/// The answer of [`QueryCursor::settle`]: the settlement's result, or the
/// wait for it, which ends within the statement's time and its cancel. An
/// error says the statement does not stand, or that its outcome is unknown
/// once the settlement may have reached its transaction's owner.
pub enum Settling<'a> {
    /// Settled here, or refused, at once.
    Done(Result<(), EngineError>),
    /// Settled once another member answers.
    Wait(std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), EngineError>> + Send + 'a>>),
}

/// The answer of [`QueryCursor::ready`].
#[derive(Debug)]
pub enum Ready {
    /// The next batch, taken from memory: never empty.
    Rows(Vec<Vec<Value>>),
    /// The cursor is exhausted: an empty [`QueryCursor::next_batch`].
    End,
    /// Only [`QueryCursor::next_batch`], on the blocking pool, can tell.
    Pull,
}
