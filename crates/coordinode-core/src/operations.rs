//! Operational introspection over live client sessions and transactions.
//!
//! A point-in-time snapshot of one node's client sessions, the requests in
//! flight on each, and the open interactive transactions this node holds as
//! their owner (with the time remaining until the server auto-aborts an idle
//! one). A session is an ingress attachment: it names the transactions it
//! last sent commands for, while the transaction lives on its owner whether
//! or not any session is attached. The session layer implements
//! [`OperationsView`] and the database implements [`TransactionsView`]; the
//! query executor reads both through these traits without depending on
//! either, keeping the layer dependency one-directional.
//!
//! The snapshot carries only plain data (millisecond deltas already computed
//! against the registry's clock), so it has no clock or `std::time` dependency
//! and crosses the trait boundary cleanly.

use alloc::string::String;
use alloc::vec::Vec;

use crate::budget::{BudgetStop, MemoryCharge};
use crate::txn::command::{TimeoutOutcome, TransactionId};

/// One open interactive transaction held by this node.
#[derive(Debug, Clone)]
pub struct TransactionSnapshot {
    /// The transaction, as its client names it.
    pub transaction: TransactionId,
    /// What ends it when it stays idle past the idle timeout.
    pub timeout_outcome: TimeoutOutcome,
    /// Milliseconds since the transaction was begun.
    pub age_ms: u64,
    /// Milliseconds until the idle reaper ends this transaction with its
    /// timeout outcome, measured from its last activity. `Some(0)` means it
    /// is due now; `None` while a command runs on it, which the reaper never
    /// interrupts.
    pub expires_in_ms: Option<u64>,
}

/// One live client session (connection) on this node.
#[derive(Debug, Clone)]
pub struct SessionSnapshot {
    /// Node-local session number, shown as `s-<number>`.
    pub session_id: u64,
    /// Remote peer address, or empty if the binding did not supply one.
    pub peer: String,
    /// Milliseconds since the session was opened.
    pub age_ms: u64,
    /// Requests currently executing on this session.
    pub in_flight: u64,
    /// The transactions this session has sent commands for and not seen end.
    pub attached: Vec<TransactionId>,
}

/// How a live change stream's batches reach its client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangeStreamTransport {
    /// A subscription of a session, within the credit its client grants.
    Session,
    /// The change-stream service's own server stream.
    Stream,
}

impl ChangeStreamTransport {
    /// The transport's name as `SHOW CHANGE STREAMS` reports it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Session => "session",
            Self::Stream => "stream",
        }
    }
}

/// What a live change stream waits for now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangeStreamWait {
    /// Its client has granted no credit left.
    Credit,
    /// Its transport has not taken the batch before the next one.
    Transport,
    /// It has delivered everything applied; it waits for the next entry.
    Applied,
    /// It reads or sends now.
    Nothing,
}

impl ChangeStreamWait {
    /// The state's name as `SHOW CHANGE STREAMS` reports it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Credit => "credit",
            Self::Transport => "transport",
            Self::Applied => "applied",
            Self::Nothing => "none",
        }
    }
}

/// One live change-stream delivery on this node, read while it runs.
#[derive(Debug, Clone)]
pub struct ChangeStreamSnapshot {
    /// How its batches reach the client.
    pub transport: ChangeStreamTransport,
    /// The namespace it reads.
    pub namespace: String,
    /// The client's address as its transport knows it; empty when unknown.
    pub peer: String,
    /// The principal it reads for; `None` for a trusted caller.
    pub principal: Option<crate::access::PrincipalId>,
    /// The registration it reads as; `None` for an ordinary watch.
    pub consumer: Option<String>,
    /// What it follows, rendered.
    pub interest: String,
    /// Milliseconds since it opened.
    pub age_ms: u64,
    /// The log position it started at.
    pub start: u64,
    /// The log position before which every entry is in a batch its transport
    /// took; `None` before the first such batch.
    pub delivered: Option<u64>,
    /// Whether the last batch taken stopped inside a transaction, whose entry
    /// is then not counted as delivered.
    pub inside_unit: bool,
    /// The log position one past the last entry this node applied; `None`
    /// when this node does not know it.
    pub applied: Option<u64>,
    /// Log entries its client may still be sent; `None` for a server stream,
    /// which has no credit.
    pub credit: Option<u64>,
    /// What it waits for now.
    pub waiting: ChangeStreamWait,
}

/// Which live change streams, and how much of each, a caller may see.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntrospectionScope {
    /// The one namespace whose streams it sees; `None` for every namespace.
    pub namespace: Option<String>,
    /// Whether it sees every stream's peer and principal; otherwise only
    /// those of its own streams.
    pub identities: bool,
}

impl IntrospectionScope {
    /// Everything: a trusted caller or the deployment's administrator.
    #[must_use]
    pub fn everything() -> Self {
        Self {
            namespace: None,
            identities: true,
        }
    }
}

/// Read side of the live session registry, injected into the query executor so
/// `SHOW SESSIONS` / `SHOW TRANSACTIONS` / `SHOW CHANGE STREAMS` can render a
/// snapshot without the query layer depending on the session layer.
///
/// A snapshot is made within the budget of the statement that reads it: `paid`
/// is charged for the list and for what its entries allocate before either is
/// made, and the entries count as the statement's work. What a refused
/// snapshot charged is the caller's to return, by dropping `paid`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot report this node's sessions",
    label = "needs `OperationsView`",
    note = "the session layer implements it on its `SessionRegistry`"
)]
pub trait OperationsView: Send + Sync {
    /// Snapshot every live session on this node, newest activity first is not
    /// guaranteed; callers that need an order sort the result.
    ///
    /// # Errors
    ///
    /// The refusal of the budget `paid` belongs to.
    fn sessions(&self, paid: &mut MemoryCharge<'_>) -> Result<Vec<SessionSnapshot>, BudgetStop>;

    /// Snapshot every live change-stream delivery on this node, of either
    /// transport; no order is guaranteed. None for a host without streams.
    ///
    /// # Errors
    ///
    /// The refusal of the budget `_paid` belongs to.
    fn change_streams(
        &self,
        _paid: &mut MemoryCharge<'_>,
    ) -> Result<Vec<ChangeStreamSnapshot>, BudgetStop> {
        Ok(Vec::new())
    }
}

/// Read side of the open interactive transactions this node holds as their
/// owner, attached to a session or not. The snapshot is paid for as those of
/// [`OperationsView`].
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot report this node's open transactions",
    label = "needs `TransactionsView`",
    note = "the embedded database implements it over its transaction registry"
)]
pub trait TransactionsView: Send + Sync {
    /// Snapshot every open transaction; no order is guaranteed.
    ///
    /// # Errors
    ///
    /// The refusal of the budget `paid` belongs to.
    fn transactions(
        &self,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<Vec<TransactionSnapshot>, BudgetStop>;
}
