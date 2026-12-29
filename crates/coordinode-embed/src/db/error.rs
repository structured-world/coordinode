//! The library's error contract.
//!
//! A call made on this member and one routed to another fail with the same
//! variants and the same fields: everything a caller needs to decide whether
//! to retry, where, and what happened is a field of the variant, and survives
//! the hop between members. The engine's own error objects stop at this
//! boundary. Those whose cause a caller can act on are classified into a
//! variant here; the rest keep their source only on the member that raised
//! them, as diagnostics ([`StorageFailure::cause`]), never as the one place a
//! field lives.

use coordinode_core::budget::BudgetStop;
use coordinode_core::group::DeploymentId;
use coordinode_core::schema::definition::ConstraintKind;
use coordinode_core::txn::command::TransactionId;
use coordinode_core::version::Mismatch;
use coordinode_modality::StoreError;
use coordinode_query::cypher::ParseError;
use coordinode_query::executor::eval::EvalError;
use coordinode_query::executor::runner::{CatalogObject, ExecutionError};
use coordinode_query::planner::PlanError;
use coordinode_query::procedure::ProcedureError;
use coordinode_storage::error::StorageError;
use coordinode_vector::hnsw::{VectorDomainError, VectorSearchError};

use super::SessionSettingRefused;
use super::interactive::TransactionEnd;
use crate::operation::{OperationId, OperationOutcome};

/// Error from database operations, whether this member ran them or another
/// member did on its behalf.
#[derive(Debug, thiserror::Error)]
pub enum DatabaseError {
    /// The statement is not valid Cypher.
    #[error("parse error: {0}")]
    Parse(ParseError),

    /// The statement parsed but no plan answers it: a fault in the statement,
    /// which running it again does not change.
    #[error("plan error: {0}")]
    Plan(String),

    #[error("semantic error: {0}")]
    Semantic(String),

    /// A session SET named a known setting with a value it cannot take.
    #[error("{setting}: {reason}")]
    SessionSetting {
        /// The setting named.
        setting: String,
        /// Why the value was refused.
        reason: String,
    },

    /// Arithmetic with no answer, or a call of a function nothing provides.
    #[error("{0}")]
    Arithmetic(EvalError),

    /// Vectors their metric cannot evaluate: in a vector function, a query
    /// vector or a scored candidate. Empty, non-finite, of different widths,
    /// or zero under cosine. Nothing was answered.
    #[error("{0}")]
    VectorDomain(VectorDomainError),

    /// A write would give the vector index on `:{label}({property})` a vector
    /// it cannot take. Nothing was written.
    #[error(
        "the vector index on :{label}({property}) cannot take the vector of node \
         {element_id}: {error}"
    )]
    VectorRefused {
        /// The indexed label.
        label: String,
        /// The indexed property.
        property: String,
        /// The elementId of the node.
        element_id: String,
        /// What is wrong with the vector.
        error: VectorDomainError,
    },

    /// A `CALL` refused before the procedure ran.
    #[error("{0}")]
    Procedure(ProcedureError),

    #[error("unsupported operation: {0}")]
    Unsupported(String),

    /// The statement spent its budget: its memory limit, its deadline, or it
    /// was cancelled. Nothing it produced so far is a complete answer.
    #[error("{0}")]
    Budget(BudgetStop),

    /// Values an index cannot hold: an entry whose key is longer than a key
    /// may be, or lists making too many entries. Nothing of the write, build
    /// or change of what a type implies holding them took effect.
    #[error("{0}")]
    IndexEntry(coordinode_core::index::derive::EntryError),

    /// An index cannot answer, and reading the records instead would run
    /// `operator` outside the statement's budget. Nothing was read or
    /// written; the same statement succeeds once the index is verified or
    /// rebuilt.
    #[error(
        "the index on :{label}({property}) cannot answer, and reading the records instead \
         would run {operator} outside the statement's resource budget; retry once the index \
         is verified or rebuilt"
    )]
    IndexUnresolved {
        /// The indexed label.
        label: String,
        /// The indexed property.
        property: String,
        /// The operator that would have run unbounded.
        operator: String,
    },

    /// A text index cannot answer yet: its reader has not followed its last
    /// write, or whether that write landed is unknown until the index is
    /// opened again. Nothing was answered; the same read succeeds once the
    /// member maintaining the index has brought it in line.
    #[error("the text index on :{label}({property}) is not ready: {reason}; retry shortly")]
    TextIndexNotReady {
        /// The indexed label.
        label: String,
        /// The indexed property.
        property: String,
        /// Why, for a person.
        reason: String,
    },

    /// Triggers fired in a chain deeper than its limit. `chain` names them in
    /// firing order.
    #[error("trigger cascade depth exceeded: current={current}, limit={limit}, chain={chain:?}")]
    CascadeOverflow {
        /// The depth reached.
        current: u32,
        /// The limit.
        limit: u32,
        /// The triggers that fired.
        chain: Vec<String>,
    },

    /// One trigger fired more often within one cascade than it allows.
    #[error("trigger cascade fanout exceeded for `{trigger}`: count={count}, limit={limit}")]
    CascadeFanoutOverflow {
        /// The trigger.
        trigger: String,
        /// How often it fired.
        count: u32,
        /// The limit.
        limit: u32,
    },

    /// A STRICT label refused an undeclared property, or a write set a
    /// computed one.
    #[error("schema violation: {0}")]
    SchemaViolation(String),

    /// A write would give a list its document property declares as unordered
    /// members one member twice. Nothing was written.
    #[error(
        "property `{property}` holds a member twice in its list of unordered members at          `{path}`"
    )]
    DuplicateMember {
        /// The document property.
        property: String,
        /// The fields leading from the property to the list, joined by a
        /// dot; empty when the property's own value is the list.
        path: String,
    },

    /// A write below a property names a place it cannot reach: the path
    /// leads through a scalar or a stored null, or names nothing in a list.
    /// Nothing was written, and what stands there is kept.
    #[error("cannot write at `{path}`: the path leads through a value that holds no such field")]
    PathNotTraversable {
        /// The path written, the property first, joined by a dot.
        path: String,
    },

    /// A write below a property ends at a value of another kind than it works
    /// on: a list to add to or remove from, a number to increment. A stored
    /// null is such a value, not an absence. Nothing was written, and what
    /// stands there is kept.
    #[error("cannot write at `{path}`: the value there is of another kind than the write works on")]
    PathTypeMismatch {
        /// The path written, the property first, joined by a dot.
        path: String,
    },

    /// An insert named a key a row of the table already holds. Nothing was
    /// written.
    #[error(
        "table `{table}` already has a row with key {key} (row {element_id}): key already exists"
    )]
    DuplicateKey {
        /// The table.
        table: String,
        /// The key, rendered.
        key: String,
        /// The elementId of the row that holds the key.
        element_id: String,
    },

    /// A write would give a value of a unique index a second holder. Nothing
    /// was written.
    #[error(
        "unique constraint violated on index `{index}`: property `{property}` already has \
         value {value} (node {element_id})"
    )]
    UniqueViolation {
        /// The unique index.
        index: String,
        /// The indexed properties, comma-separated.
        property: String,
        /// The value, rendered.
        value: String,
        /// The elementId of the node that holds the value.
        element_id: String,
    },

    /// A unique index still being built cannot prove a value free within its
    /// read limit. Nothing was written; the same write succeeds once the
    /// build is done.
    #[error(
        "unique index `{index}` is still being built and proving the value free would read \
         more than {limit} stored nodes; retry once the build is done"
    )]
    UniquenessUnresolved {
        /// The unique index being built.
        index: String,
        /// The most stored node rows one proof reads.
        limit: u64,
    },

    /// A write would leave a node breaking a constraint of its label.
    /// Nothing was written.
    #[error(
        "constraint `{constraint}` ({kind}) violated on :{label}: property `{property}` of node \
         {element_id} {}",
        constraint_problem(kind)
    )]
    ConstraintViolation {
        /// The constraint.
        constraint: String,
        /// What it requires.
        kind: Box<ConstraintKind>,
        /// The constrained label.
        label: String,
        /// The property that breaks it.
        property: String,
        /// The elementId of the node.
        element_id: String,
    },

    /// A statement tried to change the key of an existing row.
    #[error(
        "column `{column}` is part of the key of table `{table}` and cannot be changed; \
         delete the row and insert a new one"
    )]
    KeyImmutable {
        /// The table.
        table: String,
        /// The key column the statement targeted.
        column: String,
    },

    /// A catalog object of the name already exists. Nothing changed.
    #[error("{object} '{name}' already exists")]
    CatalogObjectExists {
        /// What kind of object holds the name.
        object: CatalogObject,
        /// The name.
        name: String,
    },

    /// A catalog object of the name exists with another definition, and the
    /// declaration asked for no change. Nothing changed.
    #[error(
        "{object} '{name}' exists at revision {revision} with another definition; \
         changing it needs an explicit change naming that revision"
    )]
    CatalogObjectDiffers {
        /// What kind of object holds the name.
        object: CatalogObject,
        /// The name.
        name: String,
        /// The revision the object is at.
        revision: u64,
    },

    /// An explicit change named a revision the object is no longer at.
    /// Nothing changed.
    #[error(
        "{object} '{name}' is at revision {current:?}, not the expected {expected}; \
         read it again before changing it"
    )]
    CatalogRevisionMismatch {
        /// What kind of object the change targets.
        object: CatalogObject,
        /// The name.
        name: String,
        /// The revision the change expected.
        expected: u64,
        /// The revision the object is at, `None` when it does not exist.
        current: Option<u64>,
    },

    /// No catalog object of the name exists. Nothing changed.
    #[error("{object} '{name}' not found")]
    CatalogObjectMissing {
        /// What kind of object was looked for.
        object: CatalogObject,
        /// The name.
        name: String,
    },

    /// A catalog change the current catalog refuses. Nothing changed.
    #[error("catalog change refused: {0}")]
    CatalogRefused(String),

    /// No interactive transaction this caller may use is held under this ID.
    ///
    /// Either it was never opened on this leader (a transaction of an earlier
    /// leader among them: a change of leader ends every open transaction), or
    /// it is already finished: committed, rolled back, aborted by a failed
    /// statement, or collected by the idle sweep; or it acts for another
    /// caller, which the ID alone does not reveal. In every case nothing is
    /// held for this caller under it, and a transaction that was never
    /// committed is run again under a new ID. It is not proof that a commit
    /// did not happen: an operation's outcome is resolved by its descriptor.
    #[error("unknown transaction {0}")]
    UnknownTransaction(TransactionId),

    /// Changes handed to a projection do not continue where it stands:
    /// read from another cursor than its received one (a batch applied
    /// already, or one after a gap), or starting inside a transaction whose
    /// beginning it did not receive. Nothing was applied; read again from
    /// the projection's received cursor.
    #[error("projection {name}: {reason}")]
    ProjectionOutOfStep {
        /// The projection.
        name: String,
        /// How the changes do not continue it.
        reason: String,
    },

    /// No projection of this name is kept here.
    #[error("no projection named {0}")]
    UnknownProjection(String),

    /// A transaction is open under this ID, or ended under it recently: an
    /// ID names one transaction, and a start never joins another. Nothing was
    /// done; a new transaction takes a newly drawn ID.
    #[error("transaction ID {0} is already in use")]
    TransactionIdInUse(TransactionId),

    /// The transaction's queue of commands waiting for their turn is full;
    /// send this one once earlier ones have answered. Nothing was done and
    /// the transaction stays open.
    #[error("transaction {0} has too many commands waiting")]
    TransactionBusy(TransactionId),

    /// A transaction that commits when it stays idle needs the client
    /// operation that commit binds, so that its client can learn the
    /// outcome; its start named none. Nothing was opened.
    #[error(
        "transaction {0} commits at idle expiry and so needs an operation its client can \
         resolve; none was named"
    )]
    OperationRequired(TransactionId),

    /// The commit names another client operation than the one the
    /// transaction was started under. Nothing was done; the transaction
    /// stays open.
    #[error("the commit of transaction {0} names another operation than its start")]
    OperationDiffers(TransactionId),

    /// The transaction stayed idle past the idle timeout and its timeout
    /// outcome committed it, under the operation its start named, which
    /// reports the commit timestamp.
    #[error("transaction {0} was committed when it stayed idle past the idle timeout")]
    TransactionCommittedOnTimeout(TransactionId),

    /// The transaction stayed idle past the idle timeout and the commit its
    /// timeout outcome made failed without proving whether it applied: the
    /// operation its start named resolves how it stands.
    #[error(
        "the commit of transaction {0} at the idle timeout has an unknown outcome; resolve its operation"
    )]
    TransactionOutcomeUnknown(TransactionId),

    /// A write was handed to the replication log and its outcome is unknown:
    /// it may have committed, or may yet. Not a refusal: retrying it blindly
    /// can apply it twice; a write bound to an operation is resolved by it.
    /// `transaction` names the interactive transaction whose commit it was.
    #[error("{cause}; the write may have been applied")]
    WriteOutcomeUnknown {
        /// Why the outcome is unknown.
        cause: coordinode_core::txn::proposal::UnknownOutcome,
        /// The transaction whose commit it was, if one.
        transaction: Option<TransactionId>,
    },

    /// The transaction ended before anything of it was submitted, so nothing
    /// of it was applied. Running it again is a new transaction.
    #[error("transaction {id} was aborted: {end}")]
    TransactionAborted {
        /// The transaction.
        id: TransactionId,
        /// Why it ended.
        end: TransactionEnd,
    },

    /// A write refused by OCC validation: a key it read was modified by a
    /// concurrent writer after its snapshot was pinned. Nothing of it was
    /// applied but the rows it wrote to a `STORAGE COLUMNAR` table, which land
    /// as they are written and stay; the message says so where there are any.
    /// Running the whole transaction (or the statement, outside one) again is
    /// the intended response.
    #[error("{}", conflict_text(transaction.as_ref(), message))]
    TransactionConflict {
        /// The interactive transaction refused; `None` for a statement that
        /// commits on its own.
        transaction: Option<TransactionId>,
        /// What the validation found.
        message: String,
    },

    /// A write refused by a declared condition: the state its result depends
    /// on no longer holds, or a concurrent transaction holds an incompatible
    /// claim on it. Nothing was applied; running it again re-reads that
    /// state.
    ///
    /// Separate from `TransactionConflict` because the two need not touch a
    /// common key: disjoint writes can break one graph condition together,
    /// and reporting that as a write conflict names the wrong cause.
    #[error("{}", invariant_text(transaction.as_ref(), reason))]
    InvariantRefused {
        /// The interactive transaction refused; `None` for a statement that
        /// commits on its own.
        transaction: Option<TransactionId>,
        /// Which condition refused it, in the words of the condition.
        reason: String,
    },

    /// A write conditioned on a record's version found a different one.
    /// Nothing was applied.
    ///
    /// The version that is there now is part of the error: a caller that has
    /// to decide whether to retry, merge or give up needs it, and making it
    /// read the record again would hand it a second race instead of an
    /// answer.
    #[error("{}", revision_text(transaction.as_ref(), *expected, *current))]
    RevisionMismatch {
        /// The interactive transaction refused; `None` for a statement that
        /// commits on its own.
        transaction: Option<TransactionId>,
        /// The version the write was conditioned on; `None` required absence.
        expected: Option<u64>,
        /// The version the record has now; `None` means it is absent.
        current: Option<u64>,
    },

    /// A write was conditioned on the version of a record, or a version was
    /// read, whose original commit is not known: the record came from a
    /// store that did not keep it. Its value still reads; a conditioned write
    /// is refused, nothing applied, until a write replaces the record.
    #[error(
        "the version of a record of the {partition} partition is not known; \
         its value reads, but a write cannot be conditioned on its version"
    )]
    RevisionUnavailable {
        /// The partition of the record.
        partition: &'static str,
    },

    /// A transaction buffered more uncommitted data than it is allowed to, and
    /// was discarded. Splitting the work into smaller transactions is the fix.
    #[error("transaction {id} exceeded its buffer limit ({buffered} > {limit} bytes)")]
    TransactionTooLarge {
        id: TransactionId,
        buffered: u64,
        limit: u64,
    },

    /// The storage engine is over its compaction-debt stop threshold and
    /// rejected the writes. Nothing was applied; retrying after a short delay
    /// succeeds once compaction catches up.
    #[error(
        "write rejected: storage is over its compaction-debt stop threshold; \
         retry after compaction catches up"
    )]
    WriteBackpressure,

    /// The member runs as many commands at once as it takes, or the
    /// command's session does: the command was refused before anything of it
    /// ran, and may be sent again.
    #[error("the member runs as many commands as it takes; this one did not run, retry it shortly")]
    MemberBusy,

    /// The write does not fit a storage endpoint's total owned footprint, its
    /// `hard_limit_bytes`: journal, tables, indexes and metadata together,
    /// with what admitted writes are promised. Nothing was applied; the write
    /// may be retried once room is made.
    #[error(
        "endpoint {endpoint_id:?} capacity exhausted (used={used_bytes}, \
         hard_limit={hard_limit_bytes}); writes rejected until usage falls below the limit"
    )]
    CapacityExhausted {
        /// The endpoint.
        endpoint_id: String,
        /// Bytes it holds and has promised.
        used_bytes: u64,
        /// Its hard limit.
        hard_limit_bytes: u64,
    },

    /// The filesystem under a durable endpoint is below its free-space
    /// reserve, so writes are refused before any reaches the disk; reads go
    /// on. Writes are admitted again once space is freed.
    #[error(
        "no space: {available_bytes} bytes free under {path}, below the {min_free_bytes}-byte \
         reserve; writes are refused until space is freed, reads continue"
    )]
    StorageFull {
        /// The endpoint path with the least free space.
        path: String,
        /// Free bytes there at the last reading.
        available_bytes: u64,
        /// The reserve writes need.
        min_free_bytes: u64,
    },

    /// The write reached a node that is not the leader, so it could not be
    /// replicated. Nothing was applied; the same write succeeds at the leader,
    /// whose id is carried here when the cluster has named one.
    #[error("not the leader{}", match leader_id {
        Some(id) => format!("; leader is node {id}"),
        None => String::from("; no leader known yet"),
    })]
    NotLeader {
        /// The node the cluster last named leader, if any. `None` while an
        /// election is in flight.
        leader_id: Option<u64>,
    },

    /// The call reached a member that serves no data now: it joined its
    /// group and has not yet received the group's namespace with its catalog,
    /// or the member it routes to refuses it as a sender (its node identity
    /// no longer verifies, the group's installed membership no longer binds
    /// it, or its client access differs from that member's). Nothing was run;
    /// the same call succeeds at a member that serves.
    #[error(
        "this member serves no data now: it has not caught up with its group, or its group does not admit it to route"
    )]
    NotServing,

    /// A session named a namespace the deployment holds no live namespace
    /// of: never created, or dropped. No session is opened; nothing ran.
    #[error("no namespace named {0}")]
    UnknownNamespace(String),

    /// A tenant-data session named no namespace: which namespace it works in
    /// is the caller's explicit choice, however many the deployment holds,
    /// never derived from the catalog. Nothing ran.
    #[error("a session must name the namespace it works in")]
    NamespaceRequired,

    /// A namespace creation named a name a live namespace already holds.
    /// Nothing was created.
    #[error("a namespace named {0} already exists")]
    NamespaceExists(String),

    /// A namespace creation named a name no namespace may have. Nothing was
    /// created.
    #[error("namespace {name} refused: {reason}")]
    NamespaceRefused {
        /// The namespace named.
        name: String,
        /// Why it was refused.
        reason: String,
    },

    /// A session named the namespace it works in for dropping: a namespace
    /// is dropped from a session of another. Nothing changed.
    #[error("namespace {0} is the one this session works in")]
    NamespaceInUse(String),

    /// The principal lacked a right at the write's place in the log: the
    /// write committed as a refusal and changed nothing. Names the
    /// principal, and the namespace with the least role that would have
    /// sufficed, or the deployment right.
    #[error("access refused: {0}")]
    AccessRefused(coordinode_core::access::AccessRefusal),

    /// A call named a principal, or asked for the deployment's catalog of
    /// namespaces or grants, of a library built without `tenancy`: such a
    /// build is one store whose access is decided by who can open its files,
    /// and refuses rather than run the call as the trusted host.
    #[error("this build has no namespaces, principals or access control: {0}")]
    WithoutTenancy(String),

    /// A statement acted for a principal bound to another namespace than the
    /// one this database works in. Nothing ran.
    #[error("the principal is bound to namespace {principal}, this session works in {session}")]
    NamespaceMismatch {
        /// The namespace the principal is bound to.
        principal: String,
        /// The namespace this session works in.
        session: String,
    },

    /// The write reached a member that does not run its group's version: it
    /// is read-only. Nothing was applied. Names both versions and the leader
    /// when known.
    #[error("this member is read-only: {0}")]
    Mismatched(Mismatch),

    /// A read at a timestamp older than the MVCC retention horizon. History
    /// that old may already be collected, so the read is refused; the same
    /// read succeeds at any timestamp from `oldest_readable` on.
    #[error(
        "snapshot timestamp {requested} is older than the MVCC retention horizon: \
         history is readable from timestamp {oldest_readable} on"
    )]
    OutsideRetention {
        /// The timestamp the read asked for.
        requested: u64,
        /// The oldest timestamp still readable when the read ran.
        oldest_readable: u64,
    },

    /// A read older than the operational retention asked for history that
    /// was never retained: nodes of a type that keeps no history, or a
    /// catalog binding not kept. Refused rather than answered from what holds
    /// now or from part of what held then.
    #[error("history not retained: {what}")]
    HistoryUncovered {
        /// What was asked for, with the system time.
        what: String,
    },

    /// The settings a statement names cannot be served together, or not on
    /// the path it took; refused before anything waited or ran.
    #[error("{0}")]
    SettingsRefused(String),

    /// The read could not be placed or fenced as its settings ask: nothing
    /// was read.
    #[error("{message}")]
    ReadFence {
        /// What stood in the way.
        kind: ReadFenceFailure,
        /// The fence's account of it.
        message: String,
    },

    /// A snapshot read whose timestamp covers a commit not yet applied, or not
    /// yet durable in the store's journal. The read does not wait for it and
    /// is not answered at another timestamp: nothing was read. A read at
    /// `ready_through` or earlier is answerable now.
    #[error(
        "snapshot timestamp {requested} is not ready: a commit it covers has not \
         landed or is not durable yet{}",
        match ready_through {
            Some(ts) => format!("; readable through timestamp {ts} now"),
            None => String::new(),
        }
    )]
    ReadNotReady {
        /// The timestamp the read asked for.
        requested: u64,
        /// The latest timestamp a read is answerable at now, when there is one.
        ready_through: Option<u64>,
    },

    /// The client operation a write carries out already stands as
    /// `outcome`, or cannot be admitted: this attempt ran or applied nothing.
    /// A committed outcome is the operation's answer, reached by an earlier
    /// attempt; `intent_differs` says that attempt meant something else (one
    /// number used for two writes). Anything else says why no attempt takes
    /// effect: aborted (excluded), retired, or not admissible now (an issuer
    /// not enrolled, closed, or past its admission window).
    #[error("operation {op:?} stands as {outcome:?}; this attempt applied nothing")]
    OperationSettled {
        /// The operation.
        op: OperationId,
        /// How it stands.
        outcome: OperationOutcome,
        /// Whether its committed outcome carries another intent.
        intent_differs: bool,
    },

    /// A descriptor names another deployment than this database's: its
    /// operation's record is not here, and nothing here can resolve it.
    #[error("the operation belongs to another deployment ({descriptor}), not this one")]
    ForeignOperation {
        /// The deployment the descriptor names.
        descriptor: DeploymentId,
    },

    /// The storage engine failed in a way no variant above classifies.
    #[error("storage error: {0}")]
    Storage(#[source] StorageFailure),

    /// A change-stream consumer's registration was refused or has ended: its
    /// handle is stale or terminated, its starting position is no longer
    /// held, its retention policy cannot be admitted, or the store is under
    /// pressure. The variant says which and what to do.
    #[error("consumer registry: {0}")]
    Consumer(#[from] coordinode_replicate::RegistryError),

    /// A failure inside the database a caller cannot act on beyond reporting
    /// it.
    #[error("{0}")]
    Other(String),

    /// The member a command had to run at could not be reached: nothing was
    /// sent to it, so the command did not run. The same command may be sent
    /// again.
    #[error("member {member} could not be reached; the command was not sent: {message}")]
    PeerUnreachable {
        /// The member.
        member: u64,
        /// Why it could not be reached.
        message: String,
    },

    /// A command was sent to the member that runs it, and its answer did not
    /// arrive whole: the command may have run, and may have committed. It is
    /// neither a refusal nor an abort. A write's outcome is resolved through
    /// its client operation; it is never simply sent again.
    #[error(
        "the answer of member {member} was lost ({failure}); the command may have run: {message}"
    )]
    PeerOutcomeUnknown {
        /// The member.
        member: u64,
        /// How the answer was lost.
        failure: PeerFailure,
        /// What the transport or the decoder reported.
        message: String,
    },
}

/// Why a read could not be fenced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadFenceFailure {
    /// This member's role does not serve the read preference or concern: it
    /// needs the leader, or a follower, and this member is not one.
    Role,
    /// This member lags too far behind to serve the read.
    Stale,
    /// The fence did not reach the position or lease it waits for in time.
    Timeout,
    /// The read's causal bound is not met on this member: refused at once
    /// when the read did not ask to wait, after its wait otherwise.
    NotReady,
}

/// How the answer of a routed command was lost.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerFailure {
    /// The connection failed or closed after the command was sent.
    Transport,
    /// The caller's deadline passed before the answer arrived.
    Deadline,
    /// The answer arrived but is not one this member can read: malformed,
    /// too large, of an unknown kind, or encoded by an incompatible codec.
    Protocol,
}

impl std::fmt::Display for PeerFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Transport => "transport failure",
            Self::Deadline => "deadline passed",
            Self::Protocol => "unreadable answer",
        })
    }
}

/// A storage failure no variant of [`DatabaseError`] classifies: its message,
/// and on the member that raised it, the engine's error as its cause.
#[derive(Debug)]
pub struct StorageFailure {
    message: String,
    cause: Option<Box<StorageError>>,
}

impl StorageFailure {
    /// A failure another member reported: its message, without a cause.
    pub fn reported(message: String) -> Self {
        Self {
            message,
            cause: None,
        }
    }

    /// What failed.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// The engine's error, on the member that raised it: a diagnostic, absent
    /// from a failure another member reported.
    pub fn cause(&self) -> Option<&StorageError> {
        self.cause.as_deref()
    }
}

impl std::fmt::Display for StorageFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for StorageFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.cause
            .as_deref()
            .map(|e| e as &(dyn std::error::Error + 'static))
    }
}

impl DatabaseError {
    /// The engine's error behind a [`DatabaseError::Storage`] raised here:
    /// how a caller on this member inspects a failure no variant classifies.
    pub fn storage_cause(&self) -> Option<&StorageError> {
        match self {
            Self::Storage(failure) => failure.cause(),
            _ => None,
        }
    }
}

fn constraint_problem(kind: &ConstraintKind) -> &'static str {
    match kind {
        ConstraintKind::Type(_) => "has a value of another type",
        _ => "is missing or null",
    }
}

impl DatabaseError {
    /// This error of a statement or transaction that wrote rows of a
    /// `STORAGE COLUMNAR` table: a conflict, which calls for another run,
    /// says that they stay.
    pub(super) fn with_landed_rows(mut self) -> Self {
        if let Self::TransactionConflict { message, .. } = &mut self {
            message.push_str(
                "; the rows written to STORAGE COLUMNAR tables stay, and another run writes \
                 them once more",
            );
        }
        self
    }
}

fn conflict_text(transaction: Option<&TransactionId>, message: &str) -> String {
    match transaction {
        Some(id) => format!("transaction {id} conflicts with a concurrent write: {message}"),
        None => format!("write conflict: {message}"),
    }
}

fn invariant_text(transaction: Option<&TransactionId>, reason: &str) -> String {
    match transaction {
        Some(id) => format!("transaction {id} was refused by an invariant: {reason}"),
        None => format!("invariant refused the write: {reason}"),
    }
}

fn revision_text(
    transaction: Option<&TransactionId>,
    expected: Option<u64>,
    current: Option<u64>,
) -> String {
    let refusal = format!("record version mismatch, expected {expected:?}, found {current:?}");
    match transaction {
        Some(id) => format!("transaction {id}: {refusal}"),
        None => refusal,
    }
}

impl From<StorageError> for DatabaseError {
    fn from(e: StorageError) -> Self {
        match e {
            StorageError::CapacityExhausted {
                endpoint_id,
                used_bytes,
                hard_limit_bytes,
            } => Self::CapacityExhausted {
                endpoint_id,
                used_bytes,
                hard_limit_bytes,
            },
            StorageError::OutOfSpace {
                path,
                available_bytes,
                min_free_bytes,
            } => Self::StorageFull {
                path,
                available_bytes,
                min_free_bytes,
            },
            // Refused only for a snapshot below the watermark, so the
            // watermark is at least 1, and the oldest readable timestamp is
            // the one below it: a read at T is served from snapshot T + 1.
            // Snapshot 0 is the bottom of the domain, read by no timestamp:
            // the clamp names the lowest one, not an overflow.
            StorageError::SnapshotOutsideRetention {
                snapshot,
                watermark,
            } if watermark > 0 => Self::OutsideRetention {
                requested: snapshot.saturating_sub(1),
                oldest_readable: watermark - 1,
            },
            StorageError::Conflict => Self::TransactionConflict {
                transaction: None,
                message: "a record read is being changed concurrently".into(),
            },
            StorageError::IndexEntry(entry) => Self::IndexEntry(entry),
            StorageError::AccessRefused(refusal) => Self::AccessRefused(refusal),
            // A write whose namespace was dropped ahead of it: the catalog
            // holds no live namespace of that id any more.
            StorageError::UnknownNamespace { namespace } => {
                Self::UnknownNamespace(format!("#{}", namespace.as_raw()))
            }
            StorageError::RevisionUnavailable { partition } => {
                Self::RevisionUnavailable { partition }
            }
            // A read stopped by its memory budget, as one through a store is.
            StorageError::Budget(stop) => Self::Budget(stop),
            other => Self::Storage(StorageFailure {
                message: other.to_string(),
                cause: Some(Box::new(other)),
            }),
        }
    }
}

impl From<StoreError> for DatabaseError {
    fn from(e: StoreError) -> Self {
        match e {
            StoreError::Storage(storage) => storage.into(),
            StoreError::Budget(stop) => Self::Budget(stop),
            StoreError::IndexEntry(entry) => Self::IndexEntry(entry),
            StoreError::VectorSearch(VectorSearchError::Domain(e)) => Self::VectorDomain(e),
            StoreError::VectorAdmission(refused) => Self::VectorDomain(refused.error),
            StoreError::HistoryUncovered { what } => Self::HistoryUncovered { what },
            other => Self::Other(other.to_string()),
        }
    }
}

impl From<ExecutionError> for DatabaseError {
    fn from(e: ExecutionError) -> Self {
        use ExecutionError as E;
        match e {
            E::Storage(storage) => storage.into(),
            E::Modality(store) => store.into(),
            E::Budget(stop) => Self::Budget(stop),
            E::ChargeTransfer(refused) => Self::Other(refused.to_string()),
            // Taken by the statement runner, which runs the rest; one that
            // reached here was not run as a first step's rest.
            E::Suspended => Self::Other(E::Suspended.to_string()),
            E::OutcomeUnknown(cause) => Self::WriteOutcomeUnknown {
                cause,
                transaction: None,
            },
            E::IndexUnresolved {
                label,
                property,
                operator,
            } => Self::IndexUnresolved {
                label,
                property,
                operator: operator.to_owned(),
            },
            E::TextIndexNotReady {
                label,
                property,
                reason,
            } => Self::TextIndexNotReady {
                label,
                property,
                reason,
            },
            E::Arithmetic(EvalError::VectorDomain(e)) | E::VectorDomain(e) => Self::VectorDomain(e),
            E::Arithmetic(EvalError::Budget(stop)) => Self::Budget(stop),
            // Those that are no arithmetic: a wrong argument, and what a
            // conditioned write of the same record is refused with.
            E::Arithmetic(e @ (EvalError::NotANode(_) | EvalError::PercentileNotNumeric(_))) => {
                Self::Semantic(e.to_string())
            }
            E::Arithmetic(EvalError::RevisionUnavailable) => Self::RevisionUnavailable {
                partition: coordinode_storage::engine::partition::Partition::Node.name(),
            },
            E::Arithmetic(eval) => Self::Arithmetic(eval),
            E::VectorRefused {
                label,
                property,
                element_id,
                error,
            } => Self::VectorRefused {
                label,
                property,
                element_id,
                error,
            },
            E::OperationSettled {
                op,
                outcome,
                intent_differs,
            } => Self::OperationSettled {
                op,
                outcome,
                intent_differs,
            },
            E::Unsupported(what) => Self::Unsupported(what),
            // The catalog's own error, carried through the statement.
            E::Catalog(failure) => match failure.downcast::<DatabaseError>() {
                Ok(own) => *own,
                Err(other) => Self::Other(other.to_string()),
            },
            E::NamespaceExists(name) => Self::NamespaceExists(name),
            E::UnknownNamespace(name) => Self::UnknownNamespace(name),
            E::Procedure(refusal) => Self::Procedure(refusal),
            E::Conflict(message) => Self::TransactionConflict {
                transaction: None,
                message,
            },
            conflict @ (E::LeadershipChanged { .. } | E::SoughtMatchCommitted { .. }) => {
                Self::TransactionConflict {
                    transaction: None,
                    message: conflict.to_string(),
                }
            }
            E::InvariantRefused(reason) => Self::InvariantRefused {
                transaction: None,
                reason,
            },
            E::RevisionMismatch { expected, current } => Self::RevisionMismatch {
                transaction: None,
                expected,
                current,
            },
            E::Backpressure => Self::WriteBackpressure,
            E::NotLeader { leader_id } => Self::NotLeader { leader_id },
            E::Mismatched(mismatch) => Self::Mismatched(mismatch),
            E::OutsideRetention {
                requested,
                oldest_readable,
            } => Self::OutsideRetention {
                requested,
                oldest_readable,
            },
            E::ReadNotReady {
                requested,
                ready_through,
            } => Self::ReadNotReady {
                requested,
                ready_through,
            },
            E::SchemaViolation(detail) => Self::SchemaViolation(detail),
            E::DuplicateMember { property, path } => Self::DuplicateMember { property, path },
            E::PathNotTraversable { path } => Self::PathNotTraversable { path },
            E::PathTypeMismatch { path } => Self::PathTypeMismatch { path },
            E::DuplicateKey {
                table,
                key,
                element_id,
            } => Self::DuplicateKey {
                table,
                key,
                element_id,
            },
            E::UniqueViolation {
                index,
                property,
                value,
                element_id,
            } => Self::UniqueViolation {
                index,
                property,
                value,
                element_id,
            },
            E::UniquenessUnresolved { index, limit } => Self::UniquenessUnresolved { index, limit },
            E::ConstraintViolation {
                constraint,
                kind,
                label,
                property,
                element_id,
            } => Self::ConstraintViolation {
                constraint,
                kind,
                label,
                property,
                element_id,
            },
            E::KeyImmutable { table, column } => Self::KeyImmutable { table, column },
            E::CatalogObjectExists { object, name } => Self::CatalogObjectExists { object, name },
            E::CatalogObjectDiffers {
                object,
                name,
                revision,
            } => Self::CatalogObjectDiffers {
                object,
                name,
                revision,
            },
            E::CatalogRevisionMismatch {
                object,
                name,
                expected,
                current,
            } => Self::CatalogRevisionMismatch {
                object,
                name,
                expected,
                current,
            },
            E::CatalogObjectMissing { object, name } => Self::CatalogObjectMissing { object, name },
            E::CatalogRefused(reason) => Self::CatalogRefused(reason),
            E::CascadeOverflow {
                current,
                limit,
                chain,
            } => Self::CascadeOverflow {
                current,
                limit,
                chain,
            },
            E::CascadeFanoutOverflow {
                trigger,
                count,
                limit,
            } => Self::CascadeFanoutOverflow {
                trigger,
                count,
                limit,
            },
            // Faults of the engine a caller cannot act on: their text is the
            // whole of what they carry.
            e @ (E::Serialization(_) | E::NodeIdLease(_) | E::FieldDictionary(_)) => {
                Self::Other(e.to_string())
            }
        }
    }
}

impl From<ParseError> for DatabaseError {
    fn from(e: ParseError) -> Self {
        Self::Parse(e)
    }
}

impl From<PlanError> for DatabaseError {
    fn from(e: PlanError) -> Self {
        match e {
            // A fault of this process, not of the statement: told apart here,
            // while the kind is known.
            PlanError::ExtensionPayloadEncode(_) => Self::Other(e.to_string()),
            _ => Self::Plan(e.to_string()),
        }
    }
}

impl From<SessionSettingRefused> for DatabaseError {
    fn from(e: SessionSettingRefused) -> Self {
        Self::SessionSetting {
            setting: e.setting.to_owned(),
            reason: e.reason,
        }
    }
}

impl From<BudgetStop> for DatabaseError {
    fn from(stop: BudgetStop) -> Self {
        Self::Budget(stop)
    }
}

impl From<coordinode_query::frontend::FrontendError> for DatabaseError {
    fn from(e: coordinode_query::frontend::FrontendError) -> Self {
        use coordinode_query::frontend::FrontendError as FE;
        match e {
            FE::Parse(p) => Self::Parse(p),
            FE::Plan(p) => p.into(),
            FE::Semantic(errors) => Self::Semantic(
                errors
                    .iter()
                    .map(|e| e.to_string())
                    .collect::<Vec<_>>()
                    .join("; "),
            ),
            FE::Message(m) => Self::Semantic(m),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
