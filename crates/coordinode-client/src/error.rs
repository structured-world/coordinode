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

    /// The TLS the client was given cannot be used: a CA certificate,
    /// client certificate or key that does not parse, or a key of an
    /// unsupported algorithm.
    #[error("TLS configuration: {0}")]
    Tls(String),

    /// No connection to the endpoint the client was built for could be made
    /// while building it.
    #[error("connection failed: {0}")]
    Connection(#[from] ConnectionError),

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

    /// Acknowledging or cancelling a registration on an ordinary watch,
    /// which registers nothing: its progress is the cursor the caller saves.
    #[error("an ordinary watch has no registration to acknowledge or cancel")]
    NotRegistered,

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

/// Why no connection to an endpoint could be made: the endpoint, and the
/// error of the attempt (the socket's, or the HTTP/2 handshake's) as its
/// [`std::error::Error::source`].
#[derive(Debug, Error)]
#[error("{endpoint}: {source}")]
pub struct ConnectionError {
    endpoint: String,
    #[source]
    source: Box<dyn std::error::Error + Send + Sync>,
}

impl ConnectionError {
    pub(crate) fn new(
        endpoint: impl Into<String>,
        source: Box<dyn std::error::Error + Send + Sync>,
    ) -> Self {
        Self {
            endpoint: endpoint.into(),
            source,
        }
    }

    /// The endpoint no connection could be made to.
    pub fn endpoint(&self) -> &str {
        &self.endpoint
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
/// Every reason the server names is a variant. One added to a later server
/// arrives as [`Reason::Other`] with the string it sent, so it is never lost.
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
    /// The transaction, or the statement outside one, conflicted with a
    /// concurrent commit, and the retry is all of it. Nothing of it was
    /// applied but the rows it wrote to a `STORAGE COLUMNAR` table: those
    /// stay, the message says so, and a retry writes them once more.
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
    /// A call to a function the server does not implement; `function`
    /// metadata names it.
    UnknownFunction,
    /// A `CALL` of a procedure the server does not have; `procedure`
    /// metadata names it.
    UnknownProcedure,
    /// A `CALL` that does not match the procedure's signature. Nothing ran.
    ProcedureCall,
    /// Division or modulo by an integer zero.
    DivideByZero,
    /// An integer result outside the 64-bit range.
    LongOverflow,
    /// Vectors their metric cannot evaluate; `problem` metadata says why.
    VectorDomain,
    /// A write would give a vector index a vector it cannot take. Nothing was
    /// written.
    VectorRefused,
    /// A transaction buffered more than it may; split the work.
    TransactionTooLarge,
    /// The write would exceed the endpoint's storage quota.
    CapacityExhausted,
    /// The data directory's disk is below its free-space reserve; writes are
    /// refused, reads go on. Retry once space is freed.
    StorageFull,
    /// A schema rule refused the write.
    SchemaViolation,
    /// A write would give an unordered list one member twice.
    DuplicateMember,
    /// A write below a property names a place it cannot reach; `path`
    /// metadata names it.
    PathNotTraversable,
    /// A write below a property ends at a value of another kind than it works
    /// on; `path` metadata names it.
    PathTypeMismatch,
    /// The member or the session runs as many commands as it takes. Nothing
    /// ran; retry after the advised delay.
    MemberBusy,
    /// A namespace creation named a name a live namespace holds; `namespace`
    /// metadata names it. Nothing was created.
    NamespaceExists,
    /// A namespace creation named a name no namespace may have. Nothing was
    /// created.
    NamespaceRefused,
    /// A namespace is dropped from a session working in it; drop it from a
    /// session of another.
    NamespaceInUse,
    /// The call acts for a principal bound to another namespace than its
    /// session's. Nothing ran.
    NamespaceMismatch,
    /// The member has not caught up with its group and serves no data.
    /// Nothing ran; the call succeeds at a member that serves.
    NotServing,
    /// The member does not run its group's version and is read-only. Nothing
    /// was applied; `leader_addr` metadata names where to write when known.
    MemberReadOnly,
    /// A time-travel read older than the retention horizon;
    /// `oldest_readable_ts` metadata is the earliest that reads.
    OutsideRetention,
    /// A time-travel read asked for history that was never kept.
    HistoryUncovered,
    /// A write concern the server cannot honour.
    InvalidWriteConcern,
    /// A statement tried to change a key column of an existing row.
    KeyImmutable,
    /// A change stream's position is no longer covered by the retained log.
    RetentionLost,
    /// A change-stream consumer's registration has ended.
    ConsumerTerminated,
    /// A change stream reached a change it cannot project into events.
    ChangeFeedUnsupported,
    /// A request field has a value the server refuses; `field` metadata
    /// names it. Nothing changed.
    InvalidField,
    /// A catalog change the catalog's current state refuses. Nothing changed.
    CatalogChangeRefused,
    /// The statement needed more memory than its limit allows. Nothing was
    /// returned or written.
    ExceedsMemoryBudget,
    /// An index the statement reads is not proved complete. Nothing was read;
    /// retry once it is verified or rebuilt.
    IndexUnresolved,
    /// A text index the statement reads cannot answer yet. Retry after the
    /// advised delay.
    TextIndexNotReady,
    /// An index cannot hold the values a write would give it. Nothing took
    /// effect.
    IndexEntryRefused,
    /// The member the command had to run at could not be reached or refused
    /// it unread: it did not run, and may be sent again.
    MemberUnreachable,
    /// A blob write on a member of a group with other members. Nothing was
    /// written.
    BlobNotReplicated,
    /// A reason this client does not name: one a later server added.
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
            "UNKNOWN_FUNCTION" => Self::UnknownFunction,
            "UNKNOWN_PROCEDURE" => Self::UnknownProcedure,
            "PROCEDURE_CALL" => Self::ProcedureCall,
            "DIVIDE_BY_ZERO" => Self::DivideByZero,
            "LONG_OVERFLOW" => Self::LongOverflow,
            "VECTOR_DOMAIN" => Self::VectorDomain,
            "VECTOR_REFUSED" => Self::VectorRefused,
            "TRANSACTION_TOO_LARGE" => Self::TransactionTooLarge,
            "CAPACITY_EXHAUSTED" => Self::CapacityExhausted,
            "STORAGE_FULL" => Self::StorageFull,
            "SCHEMA_VIOLATION" => Self::SchemaViolation,
            "DUPLICATE_MEMBER" => Self::DuplicateMember,
            "PATH_NOT_TRAVERSABLE" => Self::PathNotTraversable,
            "PATH_TYPE_MISMATCH" => Self::PathTypeMismatch,
            "MEMBER_BUSY" => Self::MemberBusy,
            "NAMESPACE_EXISTS" => Self::NamespaceExists,
            "NAMESPACE_REFUSED" => Self::NamespaceRefused,
            "NAMESPACE_IN_USE" => Self::NamespaceInUse,
            "NAMESPACE_MISMATCH" => Self::NamespaceMismatch,
            "NOT_SERVING" => Self::NotServing,
            "MEMBER_READ_ONLY" => Self::MemberReadOnly,
            "OUTSIDE_RETENTION" => Self::OutsideRetention,
            "HISTORY_UNCOVERED" => Self::HistoryUncovered,
            "INVALID_WRITE_CONCERN" => Self::InvalidWriteConcern,
            "KEY_IMMUTABLE" => Self::KeyImmutable,
            "RETENTION_LOST" => Self::RetentionLost,
            "CONSUMER_TERMINATED" => Self::ConsumerTerminated,
            "CHANGE_FEED_UNSUPPORTED" => Self::ChangeFeedUnsupported,
            "INVALID_FIELD" => Self::InvalidField,
            "CATALOG_CHANGE_REFUSED" => Self::CatalogChangeRefused,
            "EXCEEDS_MEMORY_BUDGET" => Self::ExceedsMemoryBudget,
            "INDEX_UNRESOLVED" => Self::IndexUnresolved,
            "TEXT_INDEX_NOT_READY" => Self::TextIndexNotReady,
            "INDEX_ENTRY_REFUSED" => Self::IndexEntryRefused,
            "MEMBER_UNREACHABLE" => Self::MemberUnreachable,
            "BLOB_NOT_REPLICATED" => Self::BlobNotReplicated,
            other => Self::Other(other.to_owned()),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
