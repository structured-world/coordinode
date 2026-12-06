//! Client error types.
//!
//! A refusal from the server arrives as a [`ServerError`]: the canonical gRPC
//! status with its `ErrorInfo` decoded, so a caller branches on [`Reason`] and
//! reads the metadata the reason names (the constraint a duplicate violated,
//! the versions of a revision mismatch, the outcome of a settled operation)
//! without parsing `grpc-status-details-bin` itself. Unary calls and session
//! frames yield the same type.

use std::collections::HashMap;
use std::time::Duration;

use thiserror::Error;
use tonic_types::StatusExt as _;

use crate::operation::{OperationOutcome, OperationRef};

/// Errors returned by [`super::CoordinodeClient`].
#[derive(Debug, Error)]
pub enum ClientError {
    /// The endpoint string is not a valid URI.
    #[error("invalid endpoint URI: {0}")]
    InvalidEndpoint(String),

    /// Failed to establish the gRPC transport connection.
    #[error("connection failed: {0}")]
    Connection(#[from] tonic::transport::Error),

    /// The server refused the request, or the call failed with a status.
    /// Boxed: a status with its details is large, and every result of the
    /// client carries this type.
    #[error("{0}")]
    Server(Box<ServerError>),

    /// The persistent session to the server ended; a new request opens a new
    /// one.
    #[error("the session to the server ended")]
    SessionClosed,

    /// The server answered a session request with something other than what
    /// the request expects.
    #[error("unexpected session answer: {0}")]
    UnexpectedAnswer(String),

    /// Source-tracking metadata value contained characters invalid for HTTP/2
    /// header values. This is always a bug in the driver — file paths and line
    /// numbers should always be ASCII-clean.
    #[error("invalid metadata value: {0}")]
    InvalidMetadata(#[from] tonic::metadata::errors::InvalidMetadataValue),

    /// A write carrying `operation` may have been submitted, and its answer
    /// did not arrive: the reply was lost, the stream or connection ended, or
    /// the call ran out of time. Whether it took effect is unknown here. It
    /// is neither a refusal nor proof that nothing was applied: resolve
    /// `operation` ([`super::CoordinodeClient::resolve_operation`]) on any
    /// connection, never run the work again under a new reference.
    #[error("outcome of operation {operation} is unknown: {cause}")]
    OutcomeUnknown {
        /// The operation to resolve.
        operation: OperationRef,
        /// What ended the wait for its answer.
        cause: Box<ClientError>,
    },

    /// The server says the operation settled already: a retry of a write that
    /// took effect, or was proven never to, runs nothing.
    #[error("operation {operation} settled already: {outcome:?}")]
    OperationSettled {
        /// The operation the retry carried.
        operation: OperationRef,
        /// How it settled.
        outcome: OperationOutcome,
        /// The refusal as the server sent it.
        source: Box<ServerError>,
    },

    /// A schema publication committed, and background work ended without
    /// putting one of its objects in force: [`crate::schema::Publication::failed`]
    /// names those objects and why. The publication stands; the other objects
    /// are as the publication reports them.
    #[error("schema publication committed, but an object was not put in force")]
    SchemaFailed {
        /// The publication, with each object's readiness.
        publication: Box<crate::schema::Publication>,
    },

    /// The caller asked for something the client cannot send.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Persisting operation allocation state before a send failed; nothing
    /// was sent.
    #[error("operation state could not be persisted: {0}")]
    Persistence(String),
}

impl From<tonic::Status> for ClientError {
    fn from(status: tonic::Status) -> Self {
        Self::Server(Box::new(ServerError::from(status)))
    }
}

impl ClientError {
    /// The server's refusal, when this is one.
    pub fn server(&self) -> Option<&ServerError> {
        match self {
            Self::Server(error) | Self::OperationSettled { source: error, .. } => Some(error),
            _ => None,
        }
    }

    /// The reason the server named, when this is a refusal carrying one.
    pub fn reason(&self) -> Option<Reason> {
        self.server().and_then(ServerError::reason)
    }

    /// Whether the write's outcome is unknown: it may have been applied, and
    /// only resolving its operation tells. A transport failure after a write
    /// left the client, or a server answer saying the outcome is unknown.
    pub fn outcome_unknown(&self) -> bool {
        match self {
            Self::OutcomeUnknown { .. } => true,
            Self::Server(error) => matches!(
                error.reason(),
                Some(
                    Reason::WriteOutcomeUnknown
                        | Reason::RoutedOutcomeUnknown
                        | Reason::TransactionOutcomeUnknown
                )
            ),
            _ => false,
        }
    }
}

/// A status the server returned, with its canonical details decoded.
#[derive(Debug, Clone)]
pub struct ServerError {
    status: tonic::Status,
    reason: Option<String>,
    domain: Option<String>,
    metadata: HashMap<String, String>,
    retry_delay: Option<Duration>,
}

impl From<tonic::Status> for ServerError {
    fn from(status: tonic::Status) -> Self {
        let details = status.get_error_details();
        let (reason, domain, metadata) = match details.error_info() {
            Some(info) => (
                Some(info.reason.clone()),
                Some(info.domain.clone()),
                info.metadata.clone(),
            ),
            None => (None, None, HashMap::new()),
        };
        let retry_delay = details.retry_info().and_then(|retry| retry.retry_delay);
        Self {
            status,
            reason,
            domain,
            metadata,
            retry_delay,
        }
    }
}

impl std::fmt::Display for ServerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.reason {
            Some(reason) => write!(
                f,
                "{} ({reason}): {}",
                self.status.code(),
                self.status.message()
            ),
            None => write!(f, "{}: {}", self.status.code(), self.status.message()),
        }
    }
}

impl std::error::Error for ServerError {}

impl ServerError {
    /// The gRPC status code.
    pub fn code(&self) -> tonic::Code {
        self.status.code()
    }

    /// The human-readable message, for logs. Not a contract: branch on
    /// [`Self::reason`] and [`Self::code`].
    pub fn message(&self) -> &str {
        self.status.message()
    }

    /// The reason the server named in its `ErrorInfo`, typed.
    pub fn reason(&self) -> Option<Reason> {
        self.reason.as_deref().map(Reason::from_wire)
    }

    /// The reason exactly as the server sent it.
    pub fn reason_str(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    /// The `ErrorInfo` domain: the server that defined the reason.
    pub fn domain(&self) -> Option<&str> {
        self.domain.as_deref()
    }

    /// Every metadata entry the `ErrorInfo` carried.
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// One metadata entry.
    pub fn meta(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    /// How long the server asks the client to wait before retrying, when it
    /// sent a `RetryInfo`.
    pub fn retry_delay(&self) -> Option<Duration> {
        self.retry_delay
    }

    /// The status as it arrived.
    pub fn status(&self) -> &tonic::Status {
        &self.status
    }

    /// The constraint a write violated (`CONSTRAINT_VIOLATION`).
    pub fn constraint(&self) -> Option<&str> {
        self.meta("constraint")
    }

    /// The unique index a duplicate collided in (`DUPLICATE_KEY`).
    pub fn index(&self) -> Option<&str> {
        self.meta("index")
    }

    /// The version a conditional commit expected (`REVISION_MISMATCH`);
    /// `None` when it required the node to be absent.
    pub fn expected_version(&self) -> Option<u64> {
        self.meta("expected_version").and_then(|v| v.parse().ok())
    }

    /// The version the node is at (`REVISION_MISMATCH`); `None` when the
    /// node does not exist.
    pub fn current_version(&self) -> Option<u64> {
        self.meta("current_version").and_then(|v| v.parse().ok())
    }

    /// The transaction the refusal names, as the server renders its ID.
    pub fn transaction(&self) -> Option<&str> {
        self.meta("transaction")
    }

    /// How a settled operation settled (`OPERATION_SETTLED`).
    pub fn settled_outcome(&self) -> Option<OperationOutcome> {
        if self.reason() != Some(Reason::OperationSettled) {
            return None;
        }
        Some(match self.meta("outcome")? {
            "COMMITTED" => OperationOutcome::Committed {
                commit_ts: self
                    .meta("commit_ts")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0),
            },
            "ABORTED" => OperationOutcome::Aborted,
            "RETIRED" => OperationOutcome::Retired,
            _ => OperationOutcome::Unknown,
        })
    }
}

/// A reason the server names in a refusal's `ErrorInfo`.
///
/// The reasons a client acts on are named; any other arrives as
/// [`Reason::Other`] with the string the server sent, so a reason added to the
/// server later is never lost.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Reason {
    /// A write would duplicate a unique key. [`ServerError::index`] names the
    /// index; `key` and `element_id` metadata the value and the holder.
    DuplicateKey,
    /// A write breaks a declared constraint; [`ServerError::constraint`]
    /// names it.
    ConstraintViolation,
    /// A unique index is still being built and cannot tell yet whether the
    /// value is free. Transient.
    UniquenessUnresolved,
    /// A conditional commit's node is no longer at the version it expected;
    /// see [`ServerError::expected_version`] and
    /// [`ServerError::current_version`].
    RevisionMismatch,
    /// The record holds no version to compare against.
    RevisionUnavailable,
    /// The transaction conflicted with a concurrent commit; nothing of it
    /// was applied, and the retry is the whole transaction.
    TransactionConflict,
    /// A guarded invariant refused the transaction; nothing was applied.
    InvariantRefused,
    /// No transaction is open under the ID (unknown, ended, or held by an
    /// earlier leader).
    UnknownTransaction,
    /// The transaction ID is already open.
    TransactionIdInUse,
    /// The transaction ended earlier (a failed statement, idle expiry, a lost
    /// stream); `end` metadata says how.
    TransactionAborted,
    /// Another command of the transaction is running; retry this command.
    TransactionBusy,
    /// The transaction committed at idle expiry.
    TransactionCommittedOnTimeout,
    /// Whether the transaction's commit at idle expiry applied is unknown.
    TransactionOutcomeUnknown,
    /// A write was handed over and its outcome is unknown.
    WriteOutcomeUnknown,
    /// A routed write's answer was lost.
    RoutedOutcomeUnknown,
    /// The operation settled earlier; see [`ServerError::settled_outcome`].
    OperationSettled,
    /// The operation reference belongs to another deployment.
    ForeignOperation,
    /// A transaction that commits at idle expiry needs an operation.
    OperationRequired,
    /// A Commit names another operation than its Begin.
    OperationDiffers,
    /// The serving member does not meet the read's bound yet. Transient.
    ReadNotReady,
    /// The member is not the leader the request needs.
    NotLeader,
    /// A schema declaration differs from the object in place.
    CatalogObjectDiffers,
    /// A schema change names a revision the object is no longer at.
    CatalogRevisionMismatch,
    /// A catalog object already exists.
    CatalogObjectExists,
    /// A catalog object does not exist.
    CatalogObjectNotFound,
    /// The statement ran out of its time.
    QueryDeadlineExceeded,
    /// The statement was cancelled.
    QueryCancelled,
    /// The server refused the write to protect itself; retry later.
    WriteBackpressure,
    /// No namespace was named and the server needs one.
    NamespaceRequired,
    /// The named namespace does not exist.
    UnknownNamespace,
    /// The caller may not do this.
    AccessRefused,
    /// The query does not parse.
    QuerySyntax,
    /// The query parses but means nothing valid.
    QuerySemantics,
    /// A reason this client does not name.
    Other(String),
}

impl Reason {
    /// The reason for `wire`, the string the server sent.
    pub fn from_wire(wire: &str) -> Self {
        match wire {
            "DUPLICATE_KEY" => Self::DuplicateKey,
            "CONSTRAINT_VIOLATION" => Self::ConstraintViolation,
            "UNIQUENESS_UNRESOLVED" => Self::UniquenessUnresolved,
            "REVISION_MISMATCH" => Self::RevisionMismatch,
            "REVISION_UNAVAILABLE" => Self::RevisionUnavailable,
            "TRANSACTION_CONFLICT" => Self::TransactionConflict,
            "INVARIANT_REFUSED" => Self::InvariantRefused,
            "UNKNOWN_TRANSACTION" => Self::UnknownTransaction,
            "TRANSACTION_ID_IN_USE" => Self::TransactionIdInUse,
            "TRANSACTION_ABORTED" => Self::TransactionAborted,
            "TRANSACTION_BUSY" => Self::TransactionBusy,
            "TRANSACTION_COMMITTED_ON_TIMEOUT" => Self::TransactionCommittedOnTimeout,
            "TRANSACTION_OUTCOME_UNKNOWN" => Self::TransactionOutcomeUnknown,
            "WRITE_OUTCOME_UNKNOWN" => Self::WriteOutcomeUnknown,
            "ROUTED_OUTCOME_UNKNOWN" => Self::RoutedOutcomeUnknown,
            "OPERATION_SETTLED" => Self::OperationSettled,
            "FOREIGN_OPERATION" => Self::ForeignOperation,
            "OPERATION_REQUIRED" => Self::OperationRequired,
            "OPERATION_DIFFERS" => Self::OperationDiffers,
            "READ_NOT_READY" => Self::ReadNotReady,
            "NOT_LEADER" => Self::NotLeader,
            "CATALOG_OBJECT_DIFFERS" => Self::CatalogObjectDiffers,
            "CATALOG_REVISION_MISMATCH" => Self::CatalogRevisionMismatch,
            "CATALOG_OBJECT_EXISTS" => Self::CatalogObjectExists,
            "CATALOG_OBJECT_NOT_FOUND" => Self::CatalogObjectNotFound,
            "QUERY_DEADLINE_EXCEEDED" => Self::QueryDeadlineExceeded,
            "QUERY_CANCELLED" => Self::QueryCancelled,
            "WRITE_BACKPRESSURE" => Self::WriteBackpressure,
            "NAMESPACE_REQUIRED" => Self::NamespaceRequired,
            "UNKNOWN_NAMESPACE" => Self::UnknownNamespace,
            "ACCESS_REFUSED" => Self::AccessRefused,
            "QUERY_SYNTAX" => Self::QuerySyntax,
            "QUERY_SEMANTICS" => Self::QuerySemantics,
            other => Self::Other(other.to_owned()),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
