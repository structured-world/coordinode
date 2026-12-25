//! Machine-readable failure reasons, carried the canonical way.
//!
//! A gRPC status code is a category, not an identity: `INVALID_ARGUMENT`
//! covers a syntax error, a division by zero and a misspelled function alike,
//! and a client that needs to tell them apart has nothing to key on. Reading
//! the message text instead works until someone rewords it.
//!
//! So every failure a client may reasonably branch on also carries a
//! `google.rpc.ErrorInfo` in the `grpc-status-details-bin` trailer, with a
//! stable [`Reason`] string, this server's [`ERROR_DOMAIN`], and whatever
//! values the caller needs to act (the offending function name, the id of a
//! transaction that no longer exists). The code and the message stay exactly
//! as they were, so a client that ignores the details is unaffected: this
//! extends the error surface, it does not change it.
//!
//! The reason strings are part of the API. Renaming one breaks callers as
//! surely as renaming an RPC, so treat this list the way you would treat the
//! proto.

use tonic::{Code, Status};
use tonic_types::{ErrorDetails, StatusExt};

/// Namespace for every reason below, as `ErrorInfo.domain`.
///
/// Reasons are only unique within a domain, so a client matching on one
/// without checking the domain can collide with another service's error when
/// both sit behind the same gateway.
pub const ERROR_DOMAIN: &str = coordinode_core::ERROR_DOMAIN;

/// Why a request failed, in terms a program can act on.
///
/// One variant per situation a caller might handle differently. Where two
/// failures call for the same handling they share a reason, since a
/// distinction nobody can act on is noise the API has to keep forever.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// The query did not parse.
    QuerySyntax,
    /// The query parsed but does not mean anything: an undefined variable, an
    /// unknown label, an aggregate where none may stand.
    QuerySemantics,
    /// A call to a function this server does not implement. The name is in
    /// the metadata under `function`.
    UnknownFunction,
    /// A `CALL` of a procedure this server does not have. The name is in the
    /// metadata under `procedure`. Terminal.
    UnknownProcedure,
    /// A `CALL` that does not match the procedure's signature: too many or
    /// missing arguments, an argument of the wrong type or value, or a YIELD
    /// of a column it does not produce. Nothing ran. Metadata carries
    /// `procedure`, and `argument` or `column` when one is at fault. Terminal.
    ProcedureCall,
    /// Division or modulo by an integer zero.
    DivideByZero,
    /// An integer operation whose exact result leaves the 64-bit range.
    LongOverflow,
    /// Vectors their metric cannot evaluate, in a vector function, a query
    /// vector or a scored candidate. Nothing was answered. Metadata carries
    /// `problem`: `dimension_mismatch` (with `left` and `right`, the two
    /// widths), `empty`, `non_finite` (with `index`, the component's
    /// position) or `zero_vector_cosine`. Terminal.
    VectorDomain,
    /// A write would give a vector index a vector it cannot take. Nothing was
    /// written. Metadata carries `label`, `property`, `element_id` and the
    /// `problem` keys of `VECTOR_DOMAIN`. Terminal.
    VectorRefused,
    /// No transaction is held under this ID on the leader: never opened
    /// there (a change of leader ends every open transaction, so the new
    /// leader knows none of the old one's), or already finished, aborted or
    /// swept. Either way the server holds nothing for it, so there is nothing
    /// left to clean up, and a transaction never committed runs again under
    /// a new ID. Metadata carries `transaction`.
    UnknownTransaction,
    /// A transaction start names an ID that is open, or ended recently.
    /// Nothing ran. Metadata carries `transaction`. Terminal for that ID: a
    /// new transaction draws a new one.
    TransactionIdInUse,
    /// The transaction ended on its leader before it was committed: a
    /// statement failed or was stopped while it ran, it stayed idle, or it
    /// was rolled back (`end` STATEMENT_FAILED, IDLE_EXPIRED, ROLLED_BACK).
    /// Nothing of it was applied. Metadata
    /// carries `transaction` and `end`. Re-running the whole transaction
    /// under a new ID is the intended response.
    TransactionAborted,
    /// Too many commands wait their turn on the same transaction. Nothing
    /// changed and the transaction stays open. Metadata carries
    /// `transaction`. Retry once earlier commands have answered.
    TransactionBusy,
    /// A transaction that commits at idle expiry was started without the
    /// client operation that commit binds. Nothing was opened. Metadata
    /// carries `transaction`. Terminal: start it again naming an operation.
    OperationRequired,
    /// A commit names another client operation than its transaction was
    /// started under. Nothing changed; the transaction stays open. Metadata
    /// carries `transaction`. Terminal for that operation.
    OperationDiffers,
    /// The transaction stayed idle past the idle timeout and its timeout
    /// outcome committed it, under the operation its start named. Metadata
    /// carries `transaction`. Terminal for that ID: the operation reports
    /// the commit timestamp.
    TransactionCommittedOnTimeout,
    /// The transaction stayed idle past the idle timeout and the commit its
    /// timeout outcome made failed without proving whether it applied.
    /// Metadata carries `transaction`. Terminal for that ID: resolve the
    /// operation its start named, never run it again blindly.
    TransactionOutcomeUnknown,
    /// A commit lost to a concurrent write; retrying the whole transaction is
    /// the intended response. Nothing of it was applied but the rows it wrote
    /// to a `STORAGE COLUMNAR` table: those stay, the message says so, and a
    /// retry writes them once more.
    TransactionConflict,
    /// A declared condition the write depends on no longer holds, or a
    /// concurrent transaction holds an incompatible claim on it. Nothing was
    /// applied; re-running the transaction re-reads that state.
    ///
    /// Told apart from `TRANSACTION_CONFLICT` so a caller can see which of the
    /// two it hit: a conflict is two transactions over one key, a refusal is
    /// two of them over one condition, which their key sets need not share.
    InvariantRefused,
    /// A write conditioned on a record's version found a different one.
    /// Nothing was applied. The metadata carries `expected_version` and
    /// `current_version`, so a caller decides what to do without reading the
    /// record again; `current_version` is absent when the record is gone.
    ///
    /// Told apart from `TRANSACTION_CONFLICT` because the caller asked for
    /// this: it named a version, and what it needs back is which version is
    /// there, not that something contended.
    RevisionMismatch,
    /// The version of a record is not known: the record came from a store
    /// that did not keep it. Its value reads; a write conditioned on its
    /// version is refused, nothing applied, until a write replaces the
    /// record. Metadata carries `partition`.
    RevisionUnavailable,
    /// A transaction buffered more uncommitted data than it may. Splitting the
    /// work into smaller transactions is the fix; retrying as-is will not help.
    TransactionTooLarge,
    /// The write would exceed the endpoint's storage quota. Metadata carries
    /// `endpoint_id`, `used_bytes` and `hard_limit_bytes`.
    CapacityExhausted,
    /// The disk under the data directory is below its free-space reserve, so
    /// writes are refused before any reaches the disk; reads go on. Metadata
    /// carries `path`, `available_bytes` and `min_free_bytes`. Retry once
    /// space is freed.
    StorageFull,
    /// A schema rule refused the write: an undeclared property on a strict
    /// label, or an attempt to set a computed one.
    SchemaViolation,
    /// A write would give a list its document property declares as unordered
    /// members one member twice. Nothing was written. Metadata carries
    /// `property` and `path`, the fields leading from the property to the
    /// list joined by a dot. Terminal: the same write is refused again.
    DuplicateMember,
    /// A write below a property named a place it cannot reach: its path
    /// leads through a scalar or a stored null, or names nothing in a list.
    /// Nothing was written. Metadata carries `path`. Terminal: the same
    /// write is refused again.
    PathNotTraversable,
    /// A write below a property ended at a value of another kind than it
    /// works on: a list to add to or remove from, a number to increment; a
    /// stored null is such a value. Nothing was written. Metadata carries
    /// `path`. Terminal: the same write is refused again.
    PathTypeMismatch,
    /// Storage is over its compaction-debt stop threshold and is shedding
    /// new writes until compaction catches up. Nothing was applied; retry
    /// after the advised delay.
    WriteBackpressure,
    /// The member runs as many commands at once as it takes, or the
    /// command's session does. The command was refused before anything of it
    /// ran; retry after the advised delay.
    MemberBusy,
    /// The call or session named no namespace: a tenant-data request names
    /// the namespace it works in. Metadata carries `header`, where to name
    /// it. Nothing ran.
    NamespaceRequired,
    /// The request named a namespace the deployment does not hold. Metadata
    /// carries `namespace`. Nothing ran.
    UnknownNamespace,
    /// A namespace creation named a name a live namespace holds. Metadata
    /// carries `namespace`. Nothing was created.
    NamespaceExists,
    /// A namespace creation named a name no namespace may have. Metadata
    /// carries `namespace`. Nothing was created.
    NamespaceRefused,
    /// A session named the namespace it works in for dropping; it is dropped
    /// from a session of another. Metadata carries `namespace`.
    NamespaceInUse,
    /// The principal the write acted for lacked a right where the write
    /// applied: nothing changed. Metadata carries `subject`, `trust_scope`
    /// and `missing` (`reader`, `writer` or `admin` with `namespace_id`;
    /// `create_namespace`; `deployment_admin`; `issuer` with the issuer in
    /// hex).
    AccessRefused,
    /// The call acted for a principal bound to another namespace than its
    /// session's. Metadata carries `principal_namespace` and `namespace`.
    /// Nothing ran.
    NamespaceMismatch,
    /// The member joined its group and has not caught up yet: it serves no
    /// data. Nothing ran; the call succeeds at a member that serves.
    NotServing,
    /// The write reached a node that is not the leader. Nothing was applied.
    /// Metadata carries `leader_id` when the cluster has named one, so the
    /// caller can retry at the right node instead of guessing.
    NotLeader,
    /// The write reached a member that does not run the version its group
    /// runs, so it is read-only. Nothing was applied. Metadata carries
    /// `member_engine_format`, `member_host_epoch`, `group_engine_format`,
    /// `group_host_epoch`, `behind` (whether the group moved past this
    /// member), `as_of_ts` (what its reads are as of), and `leader_id` and
    /// `leader_addr` when known, so the caller retries at the leader.
    MemberReadOnly,
    /// A time-travel read (`AS OF TIMESTAMP`, `ReadConcern.at_timestamp`)
    /// older than the MVCC retention horizon; that history may be collected.
    /// Metadata carries `oldest_readable_ts`, the earliest timestamp the same
    /// read succeeds at. Terminal for that timestamp: the horizon only moves
    /// forward.
    OutsideRetention,
    /// A time-travel read older than the MVCC retention horizon asked for
    /// history that was never retained: nodes of a type that keeps no
    /// history, or a catalog binding not kept. Nothing was answered. Terminal
    /// for that read: the message names what was missing and at which time.
    HistoryUncovered,
    /// A write concern the server cannot honour: an unknown mode or journal
    /// value, a member count above the group's size, or a volatile journal
    /// level asked of more than one member. Terminal for that request; the
    /// message names the offending combination.
    InvalidWriteConcern,
    /// A read at a named timestamp covers a commit that has not landed, or
    /// is not durable yet, and the server does not wait for it. Nothing was
    /// read. Metadata carries `requested_ts` and, when there is one,
    /// `ready_through_ts`, the latest timestamp answerable now. Retry after
    /// the advised delay, or read at `ready_through_ts`.
    ReadNotReady,
    /// A write gave a unique key a second holder: a table's key, or a value of
    /// a unique index. Nothing was written. Metadata carries `key` and
    /// `element_id` (the node that holds it), plus `table` for a table key or
    /// `index` and `property` for a unique index. Terminal: the same write
    /// will be refused again.
    DuplicateKey,
    /// A write takes a value of a unique index still being built, and
    /// proving that no stored node the build has not reached holds it would
    /// read more than the configured limit. Nothing was written; the value
    /// may be free. Metadata carries `index` and `limit`. Retry once the
    /// build is done.
    UniquenessUnresolved,
    /// A statement tried to change a key column of an existing row. Metadata
    /// carries `table` and `column`. Terminal.
    KeyImmutable,
    /// A write would leave a node breaking a constraint of its label: a
    /// required property missing or null, or a value of another type.
    /// Nothing was written. Metadata carries `constraint`, `kind`, `label`,
    /// `property` and `element_id`. Terminal: the same write is refused again.
    ConstraintViolation,
    /// A change stream's position is no longer covered by the retained log:
    /// the entries after it were purged, so the stream cannot continue from
    /// there without a gap. Metadata carries `requested_index` and
    /// `first_retained_index` when the position is known. Terminal for that
    /// position: resubscribing from the same token is refused again.
    RetentionLost,
    /// A change-stream consumer's registration has ended: it was cancelled.
    /// Metadata carries `incarnation`, `reason` and
    /// `checkpoint` (the last position acknowledged). Terminal for that
    /// incarnation: registering the id again starts a new one.
    ConsumerTerminated,
    /// A change stream reached a unit it cannot project into events: a
    /// change recorded without the context that says what it means. The
    /// stream does not pass it. Metadata carries `log_index`, the entry the
    /// stream stands at. Terminal for that position.
    ChangeFeedUnsupported,
    /// A request field has a value the server refuses: missing, malformed
    /// or contradicting another field. Nothing changed. Metadata carries
    /// `field`, the path of the field; `BadRequest` describes the violation.
    /// Terminal: the same request is refused again.
    InvalidField,
    /// A catalog object of the name already exists: a label, edge type,
    /// constraint or index. Nothing changed. Metadata carries `object` and
    /// `name`, also given as `ResourceInfo`. Terminal for that name.
    CatalogObjectExists,
    /// No catalog object of the name exists. Nothing changed. Metadata
    /// carries `object` and `name`, also given as `ResourceInfo`.
    CatalogObjectNotFound,
    /// A catalog change the catalog's current state refuses: a definition
    /// its constraints cannot hold under, a constraint still being
    /// validated, a dependency that forbids it. Nothing changed. Terminal
    /// until that state changes.
    CatalogChangeRefused,
    /// A declaration differs from the catalog object of its name and does
    /// not ask for a change: the object asked for is not the one in place.
    /// Nothing changed. Metadata carries `object`, `name` and `revision`,
    /// the revision a change would name. Terminal for that declaration.
    CatalogObjectDiffers,
    /// A change names a revision its object is no longer at, or an object
    /// that does not exist. Nothing changed. Metadata carries `object`,
    /// `name`, `expected` and `current` (empty when the object does not
    /// exist). Terminal: the client reads the object again and decides.
    CatalogRevisionMismatch,
    /// The statement needed more memory than its limit allows. Nothing it
    /// produced is returned and nothing was written. Metadata carries
    /// `requested_bytes`, `used_bytes` and `limit_bytes`. Terminal at that
    /// limit: raise `query_memory_limit_mb`, or narrow the query.
    ExceedsMemoryBudget,
    /// The statement ran past its deadline and was stopped. Nothing it
    /// produced is returned.
    QueryDeadlineExceeded,
    /// The statement was cancelled and stopped. Nothing it produced is
    /// returned.
    QueryCancelled,
    /// An index the statement reads is not proved complete, and answering
    /// from the records instead would run part of the statement outside its
    /// resource budget. Refused before reading anything. Metadata carries
    /// `label`, `property` and `operator`. Retry once the index is verified
    /// or rebuilt.
    IndexUnresolved,
    /// A text index the statement reads cannot answer yet: its reader has
    /// not followed its last write, or whether that write landed is unknown
    /// until the index is opened again. Nothing was answered. Metadata
    /// carries `label` and `property`. Retry after the advised delay.
    TextIndexNotReady,
    /// An index cannot hold the values a write, an index build or a change
    /// of what a type implies would give it: an entry key longer than a key
    /// may be (metadata `key_length`), or lists making more entries than one
    /// node may take in one index (metadata `fan_out`). Nothing took effect.
    /// Terminal: the same values are refused again.
    IndexEntryRefused,
    /// The client operation the write carries out already stands settled, or
    /// cannot be admitted: this attempt ran and applied nothing. Metadata
    /// carries `outcome` (COMMITTED, ABORTED, UNKNOWN or RETIRED,
    /// as `OperationState` names them), `commit_ts` for a committed one, and
    /// `intent_differs` ("true" when the operation's number was used for
    /// another write). Terminal: a COMMITTED outcome is the write's answer;
    /// any other means no attempt of it takes effect now.
    OperationSettled,
    /// An operation reference names another deployment than this server's:
    /// its record is not here, and nothing here resolves it. Metadata carries
    /// `deployment`, the one the reference names. Terminal.
    ForeignOperation,
    /// The member a command had to run at, the leader, could not be reached
    /// or refused it before reading it: the command did not run. Metadata
    /// carries `member`. The same command may be sent again.
    MemberUnreachable,
    /// The command reached the member that runs it, and its answer was lost:
    /// it may have run, and a write may have committed. Neither a refusal
    /// nor an abort. Metadata carries `member` and `failure` (TRANSPORT,
    /// DEADLINE or PROTOCOL). Terminal for a write: its outcome is resolved
    /// through its operation, never by sending it again.
    RoutedOutcomeUnknown,
    /// A write was handed to the replication log and its outcome is unknown:
    /// the leader stepped down while it waited, it was not seen committed, its
    /// write concern timed out, or its statement's time ran out (then the
    /// code is DEADLINE_EXCEEDED). It may have committed, or may yet; it is
    /// never rolled back. Metadata carries `cause` (LEADERSHIP_LOST,
    /// NOT_SEEN_COMMITTED, WRITE_CONCERN_TIMEOUT or STATEMENT_DEADLINE) and
    /// `transaction` when it was the commit of one. Terminal: its outcome is resolved through its
    /// operation or by reading it back, never by sending it again blindly.
    WriteOutcomeUnknown,
    /// A blob write on a member of a group with other members: blob payload
    /// is held durably on the member that wrote it and is not yet carried to
    /// the others, so the group could lose it on a leader change. Refused
    /// before anything is written. Metadata carries `members`. Terminal: no
    /// retry succeeds until the group is one member again.
    BlobNotReplicated,
}

impl Reason {
    /// The wire form. Stable: callers match on these strings.
    pub const fn as_str(self) -> &'static str {
        match self {
            Reason::QuerySyntax => "QUERY_SYNTAX",
            Reason::QuerySemantics => "QUERY_SEMANTICS",
            Reason::UnknownFunction => "UNKNOWN_FUNCTION",
            Reason::UnknownProcedure => "UNKNOWN_PROCEDURE",
            Reason::ProcedureCall => "PROCEDURE_CALL",
            Reason::DivideByZero => "DIVIDE_BY_ZERO",
            Reason::LongOverflow => "LONG_OVERFLOW",
            Reason::VectorDomain => "VECTOR_DOMAIN",
            Reason::VectorRefused => "VECTOR_REFUSED",
            Reason::UnknownTransaction => "UNKNOWN_TRANSACTION",
            Reason::TransactionIdInUse => "TRANSACTION_ID_IN_USE",
            Reason::TransactionAborted => "TRANSACTION_ABORTED",
            Reason::TransactionBusy => "TRANSACTION_BUSY",
            Reason::OperationRequired => "OPERATION_REQUIRED",
            Reason::OperationDiffers => "OPERATION_DIFFERS",
            Reason::TransactionCommittedOnTimeout => "TRANSACTION_COMMITTED_ON_TIMEOUT",
            Reason::TransactionOutcomeUnknown => "TRANSACTION_OUTCOME_UNKNOWN",
            Reason::TransactionConflict => "TRANSACTION_CONFLICT",
            Reason::InvariantRefused => "INVARIANT_REFUSED",
            Reason::RevisionMismatch => "REVISION_MISMATCH",
            Reason::RevisionUnavailable => "REVISION_UNAVAILABLE",
            Reason::TransactionTooLarge => "TRANSACTION_TOO_LARGE",
            Reason::CapacityExhausted => "CAPACITY_EXHAUSTED",
            Reason::StorageFull => "STORAGE_FULL",
            Reason::SchemaViolation => "SCHEMA_VIOLATION",
            Reason::DuplicateMember => "DUPLICATE_MEMBER",
            Reason::PathNotTraversable => "PATH_NOT_TRAVERSABLE",
            Reason::PathTypeMismatch => "PATH_TYPE_MISMATCH",
            Reason::WriteBackpressure => "WRITE_BACKPRESSURE",
            Reason::MemberBusy => "MEMBER_BUSY",
            Reason::NamespaceRequired => "NAMESPACE_REQUIRED",
            Reason::UnknownNamespace => "UNKNOWN_NAMESPACE",
            Reason::NamespaceExists => "NAMESPACE_EXISTS",
            Reason::NamespaceRefused => "NAMESPACE_REFUSED",
            Reason::NamespaceInUse => "NAMESPACE_IN_USE",
            Reason::AccessRefused => "ACCESS_REFUSED",
            Reason::NamespaceMismatch => "NAMESPACE_MISMATCH",
            Reason::NotServing => "NOT_SERVING",
            Reason::NotLeader => "NOT_LEADER",
            Reason::MemberReadOnly => "MEMBER_READ_ONLY",
            Reason::OutsideRetention => "OUTSIDE_RETENTION",
            Reason::HistoryUncovered => "HISTORY_UNCOVERED",
            Reason::InvalidWriteConcern => "INVALID_WRITE_CONCERN",
            Reason::ReadNotReady => "READ_NOT_READY",
            Reason::DuplicateKey => "DUPLICATE_KEY",
            Reason::UniquenessUnresolved => "UNIQUENESS_UNRESOLVED",
            Reason::KeyImmutable => "KEY_IMMUTABLE",
            Reason::ConstraintViolation => "CONSTRAINT_VIOLATION",
            Reason::RetentionLost => "RETENTION_LOST",
            Reason::ConsumerTerminated => "CONSUMER_TERMINATED",
            Reason::ChangeFeedUnsupported => "CHANGE_FEED_UNSUPPORTED",
            Reason::InvalidField => "INVALID_FIELD",
            Reason::CatalogObjectExists => "CATALOG_OBJECT_EXISTS",
            Reason::CatalogObjectNotFound => "CATALOG_OBJECT_NOT_FOUND",
            Reason::CatalogChangeRefused => "CATALOG_CHANGE_REFUSED",
            Reason::CatalogObjectDiffers => "CATALOG_OBJECT_DIFFERS",
            Reason::CatalogRevisionMismatch => "CATALOG_REVISION_MISMATCH",
            Reason::ExceedsMemoryBudget => "EXCEEDS_MEMORY_BUDGET",
            Reason::QueryDeadlineExceeded => "QUERY_DEADLINE_EXCEEDED",
            Reason::QueryCancelled => "QUERY_CANCELLED",
            Reason::IndexUnresolved => "INDEX_UNRESOLVED",
            Reason::TextIndexNotReady => "TEXT_INDEX_NOT_READY",
            Reason::IndexEntryRefused => "INDEX_ENTRY_REFUSED",
            Reason::OperationSettled => "OPERATION_SETTLED",
            Reason::ForeignOperation => "FOREIGN_OPERATION",
            Reason::MemberUnreachable => "MEMBER_UNREACHABLE",
            Reason::RoutedOutcomeUnknown => "ROUTED_OUTCOME_UNKNOWN",
            Reason::WriteOutcomeUnknown => "WRITE_OUTCOME_UNKNOWN",
            Reason::BlobNotReplicated => "BLOB_NOT_REPLICATED",
        }
    }

    /// The retry advice for a retryable reason, `None` for a terminal one.
    ///
    /// This is the server's own judgement, published (as `RetryInfo`) so that
    /// a client does not have to encode a table of ours.
    ///
    /// A conflict says "retry now": it is resolved by re-running the
    /// transaction, not by waiting, and the explicit zero delay is what stops
    /// a client from inventing a backoff for a condition backing off does not
    /// help. An invariant refusal answers the same way and for the same
    /// reason: the retry re-reads the state the condition is evaluated
    /// against, and waiting does not change what it will read. Backpressure says the opposite: the server is shedding writes
    /// until compaction catches up, so an immediate retry would bounce off
    /// the same verdict; the delay is a floor for the client's backoff.
    ///
    /// A leader change also says "retry now", and for the same reason a
    /// conflict does: waiting changes nothing, the write has to go somewhere
    /// else. When the metadata names a leader the retry is a redirect; when
    /// an election is still in flight it is a short poll, and the client's own
    /// backoff governs how often, which is why the floor here stays zero.
    /// A read-only member answers the same way: the write belongs at the
    /// leader its metadata names.
    ///
    /// A version mismatch deliberately advises nothing. The caller named a
    /// version, so what happens next is its decision and not a delay: it may
    /// retry against the version in the metadata, merge, or stop. Advising a
    /// retry would tell it to repeat a write whose premise the server has
    /// just disproved.
    pub const fn retry_delay(self) -> Option<std::time::Duration> {
        match self {
            Reason::TransactionConflict
            | Reason::TransactionAborted
            | Reason::InvariantRefused
            | Reason::NotLeader
            | Reason::MemberReadOnly => Some(std::time::Duration::ZERO),
            // The command in flight answers within its own statement time;
            // a short floor keeps a pipelining client from spinning on it.
            Reason::TransactionBusy => Some(std::time::Duration::from_millis(10)),
            Reason::WriteBackpressure => Some(std::time::Duration::from_millis(500)),
            // A slot frees as soon as any running command ends.
            Reason::MemberBusy => Some(std::time::Duration::from_millis(50)),
            // The commits a named timestamp covers land within microseconds
            // and become durable within the journal's flush interval.
            Reason::ReadNotReady => Some(std::time::Duration::from_millis(50)),
            // Space comes back when someone frees it, not soon: a floor that
            // keeps clients from hammering a node that only serves reads.
            Reason::StorageFull => Some(std::time::Duration::from_secs(5)),
            // The proof shrinks as the build covers more of the stored
            // nodes; an immediate retry reads almost as much again.
            Reason::UniquenessUnresolved => Some(std::time::Duration::from_secs(1)),
            // The index answers again once its check proves it, which takes
            // a verification pass, not a moment.
            Reason::IndexUnresolved => Some(std::time::Duration::from_secs(5)),
            // The worker maintaining the index retries a lagging reader
            // every second; an index whose last write is unknown answers
            // after it is opened again, which no shorter wait brings.
            Reason::TextIndexNotReady => Some(std::time::Duration::from_secs(1)),
            // Nothing ran; a member that could not be reached is usually back
            // or replaced within an election.
            Reason::MemberUnreachable => Some(std::time::Duration::from_millis(100)),
            _ => None,
        }
    }
}

/// Build a status that carries `reason` alongside the usual code and message.
///
/// `metadata` holds the values a caller needs to act on the failure rather
/// than merely report it, and is keyed by short snake_case names.
pub fn status_with_reason(
    code: Code,
    message: impl Into<String>,
    reason: Reason,
    metadata: impl IntoIterator<Item = (&'static str, String)>,
) -> Status {
    let metadata: std::collections::HashMap<String, String> = metadata
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    let mut details = ErrorDetails::with_error_info(reason.as_str(), ERROR_DOMAIN, metadata);
    if let Some(delay) = reason.retry_delay() {
        details.set_retry_info(Some(delay));
    }
    Status::with_error_details(code, message, details)
}

/// `INVALID_ARGUMENT` for request field `field` (its path, such as
/// `properties[2].type`), with the violation in `BadRequest`.
pub fn invalid_field(field: impl Into<String>, description: impl Into<String>) -> Status {
    let field = field.into();
    let description = description.into();
    let metadata = std::collections::HashMap::from([("field".to_string(), field.clone())]);
    let mut details =
        ErrorDetails::with_error_info(Reason::InvalidField.as_str(), ERROR_DOMAIN, metadata);
    details.add_bad_request_violation(field.clone(), description.clone());
    Status::with_error_details(
        Code::InvalidArgument,
        format!("{field}: {description}"),
        details,
    )
}

/// The transaction ID request field `field` carries, or `INVALID_ARGUMENT`
/// when its bytes are not one.
pub fn transaction_id(
    field: &str,
    bytes: &[u8],
) -> Result<coordinode_embed::TransactionId, Status> {
    coordinode_embed::TransactionId::from_bytes(bytes)
        .map_err(|_| invalid_field(field, "a transaction ID is a UUID of 16 bytes"))
}

/// A status naming catalog object `name` of kind `object`, as the subject of
/// `reason`, with the object also given as `ResourceInfo`.
pub fn catalog_object_status(
    code: Code,
    message: impl Into<String>,
    reason: Reason,
    object: &str,
    name: &str,
) -> Status {
    let metadata = std::collections::HashMap::from([
        ("object".to_string(), object.to_string()),
        ("name".to_string(), name.to_string()),
    ]);
    let mut details = ErrorDetails::with_error_info(reason.as_str(), ERROR_DOMAIN, metadata);
    details.set_resource_info(object, name, "", "");
    Status::with_error_details(code, message, details)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
