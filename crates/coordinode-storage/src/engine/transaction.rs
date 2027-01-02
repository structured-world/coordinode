//! Layer-3 transaction context.
//!
//! Owns the per-statement transactional state and is **modality-agnostic** —
//! its surface is `get` / `put` / `delete` / `prefix_scan` over
//! `(Partition, key)` plus the MVCC read snapshot and the OCC read-set.
//! Layer-4 modality stores (`NodeStore`, `EdgeStore`, …) take a
//! `&mut Transaction` and translate their typed arguments into partition+key
//! calls; the Layer-5 query engine holds only this handle and never names a
//! partition or a key encoder.
//!
//! Why here (the storage layer) and not in the query engine: MVCC snapshot
//! coordination and OCC read/write-set management are storage-layer
//! responsibilities; keeping the transaction modality-agnostic preserves the
//! dependency direction (modality stores depend down on the transaction, the
//! transaction never knows the modality taxonomy).
//!
//! Scope of this module: the read path, the read-your-own-writes write buffer,
//! and the commutative merge buffers (adjacency adds/removes and node document
//! deltas). Conflict detection is write-set first-committer-wins at commit;
//! reads are not tracked at the default level (the OCC scope exists for the
//! opt-in serializable level and FOR UPDATE, which pin keys selectively).
//! Commit orchestration (validation + commit-ts assignment +
//! write-concern-aware flush) still lives in the query engine, which drains
//! these buffers via the `take_*` accessors.

use std::collections::{BTreeMap, HashMap};

use coordinode_core::budget::{table_bytes, table_growth};
use coordinode_core::graph::edge::PostingList;
use coordinode_core::txn::invariant::{Claim, ClaimSet};
use coordinode_core::txn::proposal::{
    MetadataCommand, Mutation, PartitionId, ProposalError, ProposalIdGenerator, ProposalPipeline,
    RaftProposal,
};
use coordinode_core::txn::sought::SoughtMatch;
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_core::txn::write_concern::{Journal, WriteConcern};

use crate::engine::cardinality::{CountChanges, TouchedType};
use crate::engine::coordinator::{MultiModalCoordinator, OccScope, SnapshotPin};
use crate::engine::core::StorageEngine;
use crate::engine::merge::{encode_add_batch, encode_counter_delta, encode_remove};
use crate::engine::node_deltas::NodeDeltas;
use crate::engine::open_txns::OpenTransaction;
use crate::engine::partition::Partition;
use crate::engine::{KeepRevision, StorageSnapshot};
use crate::error::{StorageError, StorageResult};

/// A key/value pair returned by [`Transaction::prefix_scan`].
pub type KvPair = (Vec<u8>, Vec<u8>);

/// A transaction's buffered point writes, `Some(value)` for a put and
/// `None` for a tombstone, in key order within each partition: a read of a
/// prefix or a range finds its own writes by a range, not by reading them
/// all.
pub type WriteBuffer = BTreeMap<(Partition, Vec<u8>), Option<Vec<u8>>>;

/// The claims [`Transaction::written_definitions`] makes, not yet stated.
struct WrittenUnder<'b> {
    claims: Vec<Claim>,
    /// The bytes of the list.
    places: usize,
    /// The most bytes of the names the claims own.
    names: usize,
    /// Pays for the list and the names.
    paid: Option<coordinode_core::budget::MemoryCharge<'b>>,
}

/// Per-statement commit policy passed to [`Transaction::commit`]. These are
/// execution-context concerns (durability level, replication wiring), not part
/// of the transaction's identity, so they are supplied at commit time rather
/// than stored on the transaction.
pub struct CommitContext<'b> {
    /// Write concern: how many members hold the write (`w`) and in what state
    /// (`journal`) before the caller is answered.
    pub write_concern: &'b WriteConcern,
    /// Raft proposal pipeline for durable application. `None` when writes go
    /// straight to the engine.
    pub pipeline: Option<&'b dyn ProposalPipeline>,
    /// Monotonic proposal-id source, paired with `pipeline`.
    pub id_gen: Option<&'b ProposalIdGenerator>,
}

/// Result of a successful [`Transaction::commit`].
#[derive(Debug)]
pub struct CommitOutcome {
    /// Commit timestamp assigned by the oracle, or `None` for a read-only
    /// transaction / legacy mode (writes already applied).
    pub commit_ts: Option<Timestamp>,
    /// Committed Raft index of this write (the causal `operationTime` token).
    /// `Some` only on the proposal-pipeline path; `None` otherwise.
    pub applied_index: Option<u64>,
}

/// Errors from [`Transaction::commit`].
#[derive(Debug, thiserror::Error)]
pub enum CommitError {
    /// Write-write conflict: a key this transaction WROTE was also written by
    /// a transaction that committed after `read_ts` (first-committer-wins).
    /// Nothing was applied, and re-running the whole transaction is the
    /// intended response.
    #[error("{0}")]
    Conflict(String),
    /// This member leads in `term`, and the attempt's view was chosen before
    /// everything the earlier leaders committed had applied here. Nothing was
    /// proposed. Answered as a conflict; a new attempt gets past it once its
    /// view is chosen after the term began applying
    /// ([`PendingCommits::term_applied`](crate::engine::pending::PendingCommits::term_applied)).
    #[error(
        "the leadership changed after the transaction's view was taken: this member leads in \
         term {term}"
    )]
    LeadershipChanged {
        /// The term this member leads in.
        term: u64,
    },
    /// The log took nothing of this attempt, and no write of a key it writes or
    /// of a record it read is the reason: its timestamp fell below what the
    /// log or the catalog had already accepted, or the leader had not applied
    /// its term's first entry. Nothing was applied. Answered as a conflict; a
    /// new attempt takes a new timestamp, and waiting for a commit in flight
    /// does not help it.
    #[error("{0}")]
    RefusedByLog(String),
    /// Underlying storage failure during flush.
    #[error(transparent)]
    Storage(StorageError),
    /// Encoding / replication-pipeline failure.
    #[error("{0}")]
    Serialization(String),
    /// The write was handed to the replication log and its outcome is
    /// unknown: it may have committed, or may yet. Not a refusal, and not
    /// safe to retry blindly; a write bound to an operation is resolved by
    /// it.
    #[error("{0}; the write may have been applied")]
    OutcomeUnknown(coordinode_core::txn::proposal::UnknownOutcome),
    /// The engine is over its compaction-debt stop threshold: new client
    /// writes are rejected until compaction catches up. Nothing was applied;
    /// retry after a short delay.
    #[error(
        "write rejected: storage is over its compaction-debt stop threshold; \
         retry after compaction catches up"
    )]
    Backpressure,
    /// This node is not the leader, so it cannot replicate the write. Nothing
    /// was applied. `leader_id` is the node the cluster last named leader, when
    /// one is known: an election in flight leaves it `None` for a moment.
    ///
    /// Structured rather than folded into a message because the answer to it
    /// is mechanical: retry the same write at the leader. Every layer above
    /// needs the id to do that, and a string cannot carry it.
    #[error("not the leader{}", match leader_id {
        Some(id) => format!("; leader is node {id}"),
        None => String::from("; no leader known yet"),
    })]
    NotLeader {
        /// The node the cluster last named leader, if any.
        leader_id: Option<u64>,
    },
    /// This member does not run the version its group runs, so it takes no
    /// writes. Nothing was applied. Kept structured so every layer above can
    /// name both versions and the leader to retry at.
    #[error("this member is read-only: {0}")]
    Mismatched(coordinode_core::version::Mismatch),
    /// The deltas staged for one counter sum to a value outside `i64`.
    /// Nothing was applied. A counter operand carries no base, so a sum that
    /// cannot exist is only discoverable where it is assembled; refusing it
    /// here keeps it out of a compaction, which has no caller to answer and
    /// would stop making progress on that partition instead.
    #[error("counter '{key}' would leave the i64 range; nothing was written")]
    CounterOverflow {
        /// The counter key whose staged deltas overflowed.
        key: String,
    },
    /// The DERIVED index work this attempt seals derives more entry effects
    /// than a member derives for one unit. Nothing was applied: every member
    /// would refuse the unit when it derives it.
    #[error(
        "the transaction changes more than {limit} derived index entries; \
         nothing was written"
    )]
    IndexFanOut {
        /// The bound on entry effects per unit.
        limit: usize,
    },
    /// A write the transaction staged did not fit the budget of the
    /// statement that staged it, so it and everything after it was not
    /// staged. Nothing was applied.
    #[error("{0}; nothing was written")]
    Budget(coordinode_core::budget::BudgetStop),
    /// A record this attempt wrote on the condition of its version has a
    /// different one. Nothing was applied.
    ///
    /// The version that is there now is carried here so the caller can
    /// decide what to do without reading the record again, and so that a
    /// retry starts from a fact rather than from another race.
    #[error("record version mismatch: expected {expected:?}, found {current:?}")]
    RevisionMismatch {
        /// The version the caller wrote against. `None` means it required
        /// the record to be absent.
        expected: Option<u64>,
        /// The version the record has now. `None` means it is absent.
        current: Option<u64>,
    },
    /// The attempt creates a match of a pattern because it found none, and
    /// one was committed past its view. Nothing it staged was applied. A new
    /// attempt gets past it once its view holds that commit.
    #[error(
        "a match of the pattern this transaction found none of was committed at \
         {commit_ts}, past its view, at node {node}",
        node = node.as_raw()
    )]
    SoughtMatchCommitted {
        /// The node of it that was written, or the source of the
        /// relationship.
        node: coordinode_core::graph::node::NodeId,
        /// The commit that wrote it.
        commit_ts: u64,
    },
    /// A condition this attempt's result depends on no longer holds, or
    /// another attempt in flight holds an incompatible one. Nothing was
    /// applied.
    ///
    /// Separate from `Conflict`, which is the write set losing first-committer
    /// -wins: two attempts can write disjoint keys and still break a graph
    /// condition together, and telling a caller "write conflict" for that
    /// would name the wrong cause.
    #[error("invariant refused the commit: {reason}")]
    InvariantRefused {
        /// Which condition refused it, in the words of the condition.
        reason: String,
    },
    /// A value this attempt gives a node in a unique index is held by
    /// another node in the post-state. Nothing was applied.
    #[error("a unique value of index generation {generation} is held by node {}", holder.as_raw())]
    UniqueValueHeld {
        /// The index generation.
        generation: coordinode_core::index::identity::GenerationId,
        /// The values the holder has in the index.
        values: Vec<coordinode_core::graph::types::Value>,
        /// The node holding it.
        holder: coordinode_core::graph::node::NodeId,
    },
    /// The client operation this attempt is bound to already stands as
    /// `outcome`, or cannot be admitted: this attempt applied nothing. A
    /// committed outcome is the operation's answer, reached by another
    /// attempt; anything else says why no attempt of it takes effect now.
    #[error("operation {op:?} stands as {outcome:?}; this attempt applied nothing")]
    OperationSettled {
        /// The operation.
        op: coordinode_core::txn::operation::OperationId,
        /// How it stands.
        outcome: coordinode_core::txn::operation::OperationOutcome,
        /// Whether a committed outcome carries another intent than this
        /// attempt's: the same number reused for a different write.
        intent_differs: bool,
    },
    /// Proving a value this attempt takes in a unique index still being
    /// built free would read more than `limit` stored rows. Nothing was
    /// applied; the value may be free, and the attempt can be retried once
    /// the build is done.
    #[error(
        "proving a unique value of index generation {generation} free would read more than \
         {limit} stored nodes; retry once the build is done"
    )]
    UniquenessUnresolved {
        /// The index generation.
        generation: coordinode_core::index::identity::GenerationId,
        /// The most stored rows one proof reads.
        limit: u64,
    },
    /// A node this attempt writes breaks the candidate definition of its
    /// label that is being proved. Nothing was applied; retrying the same
    /// write is refused the same way.
    #[error(
        "node {node} breaks the definition of :{label} being certified ({reason})",
        node = node.as_raw()
    )]
    CandidateViolation {
        /// The label.
        label: String,
        /// The node written.
        node: coordinode_core::graph::node::NodeId,
        /// What it breaks.
        reason: String,
    },
    /// The definition of a relationship type this attempt publishes does not
    /// fit the relationships stored under it. Nothing was applied: neither
    /// the definition nor the data changed.
    #[error(
        "the definition of relationship type '{edge_type}' does not fit what is stored: {reason}"
    )]
    DefinitionContradicted {
        /// The relationship type.
        edge_type: String,
        /// The identity or rule that does not fit, and where.
        reason: String,
    },
    /// The definition of a label this attempt publishes, or its drop, does not
    /// fit the labels it implies or the types implying it. Nothing was
    /// applied; the same definition is refused the same way while they stand.
    #[error("label :{label} cannot be changed so: {reason}")]
    ImplicationContradicted {
        /// The label.
        label: String,
        /// The two labels that disagree, and over what.
        reason: String,
    },
    /// The definition of a relationship type this attempt writes relationships
    /// of was published past its view. Nothing was applied; a new attempt
    /// writes them under the definition it reads.
    #[error(
        "the definition of relationship type '{edge_type}' changed past the view its \
         relationships were written under"
    )]
    DefinitionChanged {
        /// The relationship type.
        edge_type: String,
    },
    /// A relationship this attempt leaves breaks the definition of its type.
    /// Nothing was applied; the same writes are refused the same way.
    #[error("a relationship of type '{edge_type}' breaks its definition: {reason}")]
    RelationshipViolation {
        /// The relationship type.
        edge_type: String,
        /// The relationship, by its ends, and the rule it breaks.
        reason: String,
    },
}

impl From<StorageError> for CommitError {
    /// A read the statement's budget stopped is the budget's refusal, not a
    /// failure of the storage.
    fn from(error: StorageError) -> Self {
        match error {
            StorageError::Budget(stop) => Self::Budget(stop),
            error => Self::Storage(error),
        }
    }
}

impl CommitError {
    /// Whether this answer to writes already given to the log or the engine
    /// says that none of them applied or will. Anything it leaves open,
    /// a failure while they were being applied included, is `false`.
    fn applied_nothing(&self) -> bool {
        matches!(
            self,
            Self::NotLeader { .. }
                | Self::Mismatched(_)
                | Self::RefusedByLog(_)
                | Self::LeadershipChanged { .. }
                | Self::OperationSettled { .. }
                | Self::Storage(
                    StorageError::AccessRefused(_)
                        | StorageError::UnknownNamespace { .. }
                        | StorageError::CapacityExhausted { .. }
                        | StorageError::OutOfSpace { .. }
                )
        )
    }
}

/// Map a storage [`Partition`] to its wire [`PartitionId`] for Raft proposals.
fn partition_to_id(p: Partition) -> PartitionId {
    match p {
        Partition::Node => PartitionId::Node,
        Partition::Adj => PartitionId::Adj,
        Partition::EdgeProp => PartitionId::EdgeProp,
        Partition::Blob => PartitionId::Blob,
        Partition::BlobRef => PartitionId::BlobRef,
        Partition::Schema => PartitionId::Schema,
        Partition::Idx => PartitionId::Idx,
        Partition::Raft => unreachable!("Raft partition is not exposed to the query layer"),
        Partition::Counter => PartitionId::Counter,
        Partition::VectorF32 => PartitionId::VectorF32,
        Partition::Registry => PartitionId::Registry,
        Partition::NodeHistory => PartitionId::NodeHistory,
        Partition::Deployment => PartitionId::Deployment,
    }
}

/// Translate a proposal-pipeline error into a [`CommitError`], keeping every
/// case a caller answers differently typed (a refusal, a write whose outcome
/// is unknown, a full endpoint) and folding the rest into a
/// serialization-class failure.
fn proposal_err_to_commit(err: ProposalError) -> CommitError {
    use coordinode_core::txn::proposal::UnknownOutcome;
    match err {
        // Handed to the log and not seen through: the write may have
        // committed. Never reported as a failure that applied nothing.
        ProposalError::LeadershipLost { term } => {
            CommitError::OutcomeUnknown(UnknownOutcome::LeadershipLost { term })
        }
        ProposalError::Timeout { retries } => {
            CommitError::OutcomeUnknown(UnknownOutcome::NotSeenCommitted { retries })
        }
        ProposalError::WriteConcernTimeout { timeout_ms } => {
            CommitError::OutcomeUnknown(UnknownOutcome::WriteConcernTimeout { timeout_ms })
        }
        ProposalError::CapacityExhausted {
            endpoint_id,
            used_bytes,
            hard_limit_bytes,
        } => CommitError::Storage(StorageError::CapacityExhausted {
            endpoint_id,
            used_bytes,
            hard_limit_bytes,
        }),
        // Kept structured all the way up: the caller's response is to retry at
        // the leader, and it needs the id to do that.
        ProposalError::NotLeader { leader_id } => CommitError::NotLeader { leader_id },
        ProposalError::Mismatched(m) => CommitError::Mismatched(m),
        // Committed as a refusal: a definite outcome that changed nothing.
        ProposalError::AccessRefused(refusal) => {
            CommitError::Storage(StorageError::AccessRefused(refusal))
        }
        // Committed as skipped: its namespace was dropped ahead of it.
        ProposalError::NamespaceDropped(namespace) => {
            CommitError::Storage(StorageError::UnknownNamespace { namespace })
        }
        // The first committed as skipped, nothing applied; of the others
        // nothing was proposed. A new attempt takes a new timestamp.
        e @ (ProposalError::CatalogBehind
        | ProposalError::BelowClosedBound { .. }
        | ProposalError::LeaderNotReady { .. }) => CommitError::RefusedByLog(e.to_string()),
        ProposalError::LeadershipChanged { term } => CommitError::LeadershipChanged { term },
        ProposalError::OutOfSpace {
            path,
            available_bytes,
            min_free_bytes,
        } => CommitError::Storage(StorageError::OutOfSpace {
            path,
            available_bytes,
            min_free_bytes,
        }),
        other => CommitError::Serialization(format!("proposal pipeline error: {other}")),
    }
}

/// What a commit answers when its keys were not admitted beside the commits
/// in flight.
fn admission_refusal_to_commit(refusal: crate::engine::pending::Refusal) -> CommitError {
    use crate::engine::pending::Refusal;
    match refusal {
        Refusal::Overlap {
            tree,
            key,
            holder_ts,
        } => CommitError::Conflict(format!(
            "write conflict: a key in the {:?} partition ({}) is already \
             being written by a transaction committing at {holder_ts}",
            tree.part,
            crate::error::printable_key(&key)
        )),
        Refusal::Reserved { tree, .. } => {
            let partition = tree.part;
            CommitError::Conflict(format!(
                "write conflict: a key in the {partition:?} partition is reserved by a \
                 commit waiting its turn to commit"
            ))
        }
        // The statement's own deadline or cancellation, met while it waited:
        // what any other wait of it would answer.
        Refusal::Stopped(stop) => CommitError::Budget(stop),
        // Not a conflict with anyone in particular: the node is holding more
        // unfinished commits than it admits, and the answer is the same one
        // backpressure gives, a retry after a delay rather than an immediate
        // one that bounces off the same ceiling.
        Refusal::AtCapacity { limit } => {
            tracing::warn!(
                limit,
                "commit refused: more commits are in flight than this node admits"
            );
            CommitError::Backpressure
        }
        // Both are met by the commit itself, which judges again or waits.
        Refusal::RulesChanged | Refusal::RuleHeld => CommitError::Conflict(
            "write conflict: the rules this transaction's writes were judged by changed".into(),
        ),
    }
}

/// How a record built on at an engine condition is rewritten over the value
/// that moved it ([`Transaction::accept_condition_rebasing`]): given the
/// value standing at the commit and the attempt's own staged value, it
/// rewrites the staged one in place and answers `true`, or leaves it and
/// answers `false` when the attempt's write cannot stand on what was written;
/// an error for a value it cannot read, which fails the commit rather than
/// passing for a conflict. The staged buffer is paid for by its capacity: a
/// rewrite longer than that is the caller's to pay for. What the value means
/// is the caller's; the engine does not read it.
pub type ConditionRebase = Box<dyn Fn(&[u8], &mut Vec<u8>) -> StorageResult<bool> + Send + Sync>;

/// A record built on as written at a version ([`Transaction::accept`]): the
/// condition stated for it, by its place among the attempt's conditions,
/// and how the attempt's write of it is rewritten when that engine condition
/// no longer holds at the commit.
struct Accepted {
    condition: usize,
    rebase: Option<ConditionRebase>,
}

/// A rule other writers are judged by that this attempt's writes settle for
/// the first time ([`Transaction::settle_rule`]).
#[derive(Debug, Clone)]
pub struct SettledRule {
    /// Where its record goes: `(partition, key)`, absent until it is settled.
    pub record: (Partition, Vec<u8>),
    /// What the record holds.
    pub value: Vec<u8>,
    /// The records that make it a rule, each as read: `(partition, key,
    /// version)` ([`StorageEngine::record_condition`]).
    pub rests_on: Vec<(Partition, Vec<u8>, u64)>,
    /// Where the rule is in force: a writer under it is judged again once
    /// this attempt is decided.
    pub scope: coordinode_core::txn::invariant::ClaimScope,
}

/// Judges the records a transaction leaves at the node keys given, once more
/// each time the rules it was judged by changed before its admission
/// ([`Transaction::commit_judged`]).
pub type Judge<'j, 'a> =
    dyn FnMut(&mut Transaction<'a>, Vec<Vec<u8>>) -> Result<(), CommitError> + 'j;

/// An attempt let in to commit ([`Transaction::admit_attempt`]): what it holds
/// until its writes are local state.
struct AdmittedAttempt<'e> {
    /// The conditions it declared; `None` when it declared none.
    reservation: Option<crate::engine::claims::Reservation>,
    /// The keys it writes.
    scope: Vec<crate::engine::pending::TreeKey>,
    /// The timestamp its writes land at.
    commit_ts: Timestamp,
    /// The registration of `scope` at `commit_ts`.
    admission: crate::engine::pending::Admission<'e>,
}

/// Who stated a version condition, which decides what a record whose commit
/// is not known answers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConditionOf {
    /// A caller naming the version it read: such a record has none, so the
    /// condition is refused whatever it names.
    Caller,
    /// The engine's own writer naming what
    /// [`StorageEngine::record_condition`] read, where
    /// [`crate::engine::UNKNOWN_REVISION`] matches a record still in that
    /// state.
    Engine,
}

/// Per-statement transaction context. See the module docs.
pub struct Transaction<'a> {
    engine: &'a StorageEngine,
    /// `None` selects legacy mode: writes apply directly to the engine with no
    /// MVCC versioning, reads bypass the snapshot. `Some` enables snapshot
    /// isolation + buffered-write atomic commit.
    oracle: Option<&'a TimestampOracle>,
    /// Read timestamp this transaction is pinned at (snapshot seqno space).
    read_ts: Timestamp,
    /// MVCC read snapshot (`= seqno`). `None` in legacy mode.
    snapshot: Option<StorageSnapshot>,
    /// Adjacency (`adj:`) time-travel snapshot. Set at statement start (reusing
    /// the MVCC snapshot when present, else `engine.snapshot()`) or overridden
    /// by `AS OF TIMESTAMP`. Adjacency posting-list base reads go through this
    /// so merge operands written after the snapshot stay invisible. Distinct
    /// from `snapshot`: in legacy mode this is still a real snapshot while the
    /// MVCC snapshot is `None`.
    adj_snapshot: Option<StorageSnapshot>,
    /// Buffered writes: `(partition, key) -> Some(value)` (put) | `None`
    /// (tombstone). Reads consult this first (read-your-own-writes); the
    /// buffer is drained atomically at commit. Empty in legacy mode (writes
    /// go straight to the engine).
    write_buffer: WriteBuffer,
    /// Lazily-created OCC read-set, pinned at `read_ts`. Every non-own-write
    /// read records its key here; `commit` validates the set against
    /// concurrent writers. `None` until the first tracked read (and always in
    /// legacy mode).
    occ_scope: Option<OccScope>,
    /// Buffered adjacency-posting merge operands, in the order they were
    /// staged. Adjacency writes are merge operands (not point writes), so they
    /// live in a separate buffer from `write_buffer` and bypass OCC conflict
    /// detection. Drained at commit.
    ///
    /// The order is the buffer's whole job. An add and a remove of one member
    /// do not commute, and both carry the same commit timestamp once the
    /// transaction commits, so nothing downstream can recover an order this
    /// buffer did not keep: whatever order reaches the merge operator is the
    /// only order that key will ever have. A transaction that removes an edge
    /// and writes it again means it to be there at the end.
    merge_adj_ops: Vec<(Vec<u8>, AdjOp)>,
    /// Buffered document deltas of node records, found by the record: a read
    /// of one applies its own to it. Drained at commit.
    merge_node_deltas: NodeDeltas,
    /// Buffered counter merge deltas: `counter key -> summed signed delta`.
    /// Commutative increments on the `counter:` partition (statistics
    /// counters, degree caches); bypass OCC like the other merge buffers.
    /// COALESCED per key: a bulk statement touching one counter N times
    /// stages one entry (and one commit-time operand), not N — the buffer
    /// and the replication proposal stay O(distinct counters), not O(ops).
    /// Drained at commit as `CounterMerge` operands; a sum that folded to
    /// zero is skipped at drain (nothing to apply).
    merge_counter_deltas: HashMap<Vec<u8>, i64>,
    /// The first counter key whose staged deltas left `i64`, if any. Held so
    /// that commit refuses instead of writing an operand no fold can apply.
    counter_overflow: Option<Vec<u8>>,
    /// The budget of the statement staging writes now, which each staged
    /// write is charged to before it is buffered; `None` charges nothing.
    write_budget: Option<std::sync::Arc<coordinode_core::budget::QueryBudget>>,
    /// What was staged before `write_budget` was set, which it did not pay
    /// for; `None` when it paid for everything staged.
    earlier: Option<EarlierWrites>,
    /// What `write_budget` paid for the collections writes are staged in,
    /// beside what lies in them.
    room: StagingRoom,
    /// The refusal that stopped staging: nothing is staged after it, and
    /// commit refuses.
    budget_refusal: Option<coordinode_core::budget::BudgetStop>,
    /// What this attempt's result depends on, stated by the writers as they
    /// go. Checked and reserved at commit: the write set alone cannot tell
    /// two attempts apart that each validated a condition the other breaks.
    claims: ClaimSet,
    /// The label schemas this attempt read, as the claims they become if it
    /// writes. Held apart from `claims` because a read alone depends on
    /// nothing a schema change can break: an attempt that only read commits
    /// whatever the schema did meanwhile.
    schema_reads: ClaimSet,
    /// Records this attempt will only write if their version is still what it
    /// read. `None` as the expected version means the record must not exist.
    ///
    /// Held apart from the write buffer because the condition is not a write:
    /// it is what makes the write admissible, and the two are checked at
    /// different points against different evidence.
    expected_versions: Vec<(Partition, Vec<u8>, Option<u64>, ConditionOf)>,
    /// Records written since the snapshot at a version this attempt read and
    /// builds on ([`Self::accept_written_at`]): their write-set check is the
    /// exact version condition stated for them in `expected_versions`, not
    /// the snapshot.
    accepted_writes: Vec<Accepted>,
    /// Records read and depended on ([`Self::protect_read`]), each with the
    /// first sequence number whose writes its read could not have seen: the
    /// commit is refused when any was written from there on, before the read
    /// or after it.
    protected_reads: rustc_hash::FxHashMap<(Partition, Vec<u8>), StorageSnapshot>,
    /// The patterns this attempt found no node of and creates one for
    /// ([`Self::depend_on_absence`]).
    sought_absent: Vec<SoughtMatch>,
    /// What [`TransactionState::buffered_bytes`] counts, changed with the
    /// buffers it counts, in a transaction that keeps it
    /// ([`TransactionState::keep_buffered_size`]).
    held_bytes: Option<usize>,
    /// Whether the statement running now reads for update.
    reading_for_update: bool,
    /// The schema generation as it stood when this attempt began. Every claim
    /// it makes is stamped with it, so a predicate evaluated here is not taken
    /// as evidence about a graph whose definitions have since changed.
    schema_generation: u64,
    /// Whether this attempt changes a schema definition. Set by the writer
    /// that stages the change, acted on once the commit lands.
    schema_changed: bool,
    /// Whether an index definition may be among the staged removals
    /// ([`Self::note_definition_removal`]).
    removes_definitions: bool,
    /// GC-watermark pin at `snapshot`, held for the transaction's life (and
    /// parked with its state between interactive statements) so compaction
    /// never collects the history this transaction reads. `None` in legacy
    /// mode, or when the snapshot was already below the watermark when set
    /// (reads then fail with `SnapshotOutsideRetention` instead of guessing).
    snapshot_pin: Option<SnapshotPin>,
    /// The first sequence number whose writes this transaction may not have
    /// seen: its snapshot, or lower when the snapshot covered commits still
    /// in flight at the moment it was set. Those commits land below the
    /// snapshot but after the reads, so validating from the snapshot alone
    /// would forgive exactly the writes this transaction missed.
    validate_from: Option<StorageSnapshot>,
    /// The term of the group's log this member's state stood in when the
    /// attempt began, before it read anything
    /// ([`crate::engine::pending::PendingCommits::applied_term`]).
    opened_in: u64,
    /// This transaction's entry among the engine's open transactions, from
    /// creation until its last state drops. `None` only once
    /// [`Self::take_state`] has moved it to the parked state.
    open: Option<OpenTransaction>,
    /// The `STORAGE COLUMNAR` tables this transaction creates and drops, the
    /// rows it stages for such tables, and the set of trees, held from the
    /// first of either until its last state drops.
    #[cfg(feature = "columnar")]
    tables: crate::engine::table_trees::TableTrees,
    /// DERIVED index work: entries staged in the write buffer that the unit
    /// logs as sealed work rather than as mutations.
    derived: derived::DerivedLedger,
    /// Key ranges this attempt removes, `(partition, start, end)`, applied in
    /// the commit's unit ahead of its point writes ([`Self::remove_range`]).
    range_removals: Vec<(Partition, Vec<u8>, Vec<u8>)>,
    /// Writes keyed by this attempt's commit timestamp, by partition and key
    /// prefix: the commit appends its timestamp to each key
    /// ([`Self::put_stamped`]). A prefix written twice keeps its last value.
    /// Ordered, so a writer reads back what it staged under one prefix
    /// ([`Self::staged_stamped`]) without walking the rest.
    stamped: BTreeMap<(Partition, Vec<u8>), Vec<u8>>,
    /// Node keys whose state as this attempt leaves them its writer checks
    /// before the commit ([`Self::note_post_state_check`]).
    post_state_checks: Vec<Vec<u8>>,
    /// The rules this attempt's writes were judged by so far
    /// ([`crate::engine::pending::PendingCommits::judging_rules`]): those in
    /// force when it began, before it asked what any of its writes has to be
    /// judged by, or a later judging's.
    judged_under: u64,
    /// The rules its writes settle for the writers after it, by its last
    /// judging ([`Self::settle_rule`]).
    settled_rules: Vec<SettledRule>,
    /// What that judging holds of the statement's budget: the rules it
    /// settled and the keys it was given ([`Self::take_post_state_checks`]).
    judging_charge: Option<coordinode_core::budget::QueryCharge>,
    /// Commits even while storage sheds writes under pressure
    /// ([`Self::exempt_from_write_pressure`]).
    pressure_exempt: bool,
    /// How long admission waits for the commits in flight on its keys
    /// instead of refusing ([`Self::wait_for_overlapping_commits`]).
    overlap_wait: Option<std::time::Duration>,
    /// Whether that wait also waits out another waiter's reservation on its
    /// keys instead of being refused by it
    /// ([`Self::wait_in_turn_for_overlapping_commits`]).
    overlap_in_turn: bool,
    /// The client operation this attempt carries out, and what it means
    /// ([`Self::bind_operation`]).
    operation: Option<(
        coordinode_core::txn::operation::OperationId,
        coordinode_core::txn::operation::IntentDigest,
    )>,
    /// The principal this transaction acts for ([`Self::act_as`]): its commit
    /// names it, and every member checks the commit's grants against it.
    actor: Option<coordinode_core::access::PrincipalId>,
    /// What this attempt's row changes mean to the change feed where they
    /// cannot say it themselves ([`Self::note_node_basis`],
    /// [`Self::note_removed_edge`]). Sealed with the unit.
    effects: EffectContext,
    /// Catalog changes staged with the attempt ([`Self::stage_catalog_change`]):
    /// they commit in the unit of its writes, at its commit timestamp.
    catalog_changes: Vec<MetadataCommand>,
}

/// The change-feed context an attempt gathers as its writers stage changes:
/// the labels each node it removes, patches or relabels stored before the
/// attempt, and the relationships it removes without naming them in a
/// forward adjacency removal. Moves with the write buffer it describes.
#[derive(Debug, Default)]
struct EffectContext {
    nodes: std::collections::BTreeMap<Vec<u8>, Vec<coordinode_core::schema::label_id::LabelId>>,
    removed_edges: std::collections::BTreeSet<Vec<u8>>,
    /// Set as the unit is sealed: the positions of its coalesced runs.
    runs: Vec<u32>,
    /// What each type label a writer routed by implied, transitively.
    implications: std::collections::BTreeMap<
        coordinode_core::schema::label_id::LabelId,
        Vec<coordinode_core::schema::label_id::LabelId>,
    >,
    /// Changes of what a type implies this attempt puts in force.
    scope_changes: Vec<coordinode_core::txn::proposal::ScopeChange>,
    /// Labels this attempt drops.
    dropped: std::collections::BTreeSet<coordinode_core::schema::label_id::LabelId>,
}

impl EffectContext {
    /// The unit operation it seals to, under this build's interpretation.
    fn seal(&mut self) -> Mutation {
        let mut effects = coordinode_core::txn::proposal::UnitEffects::new();
        effects.nodes = std::mem::take(&mut self.nodes)
            .into_iter()
            .map(|(key, labels)| coordinode_core::txn::proposal::NodeBasis { key, labels })
            .collect();
        effects.removed_edges = std::mem::take(&mut self.removed_edges)
            .into_iter()
            .collect();
        effects.runs = std::mem::take(&mut self.runs);
        // A type implying nothing is recorded too: the projection refuses a
        // node whose type the unit names no implication for, rather than
        // read its absence as "nothing".
        effects.implications = std::mem::take(&mut self.implications)
            .into_iter()
            .map(|(label, implies)| coordinode_core::txn::proposal::Implication { label, implies })
            .collect();
        effects.scope_changes = std::mem::take(&mut self.scope_changes);
        effects.dropped = std::mem::take(&mut self.dropped).into_iter().collect();
        Mutation::Effects(effects)
    }
}

/// Whether a unit holding `mutations` changes application data, which the
/// change feed projects: node, relationship, blob and vector rows and node
/// history. Index entries, counters, catalog and registry records are not.
fn changes_application_data(mutations: &[Mutation]) -> bool {
    mutations.iter().any(|m| match m {
        Mutation::Put { partition, .. }
        | Mutation::Delete { partition, .. }
        | Mutation::Merge { partition, .. }
        | Mutation::RemoveRange { partition, .. } => matches!(
            partition,
            PartitionId::Node
                | PartitionId::Adj
                | PartitionId::EdgeProp
                | PartitionId::Blob
                | PartitionId::BlobRef
                | PartitionId::VectorF32
                | PartitionId::NodeHistory
        ),
        // A row of a table is a node.
        Mutation::TableRow { .. } => true,
        Mutation::Command(_)
        | Mutation::Derive(_)
        | Mutation::Operation(_)
        | Mutation::Effects(_)
        | Mutation::Namespace(_)
        | Mutation::Actor(_) => false,
    })
}

/// The borrow-free owned state of a [`Transaction`] — everything except the
/// `engine` / `oracle` borrows. An interactive multi-statement transaction
/// parks this in a leader-local registry between statements and
/// rebuilds a [`Transaction`] around it (via [`Transaction::resume`]) for each
/// statement, so the pinned snapshot, write buffer, OCC read-set, and merge
/// buffers persist across statements while the transaction itself stays a
/// short-lived borrow. Produced by [`Transaction::into_state`].
pub struct TransactionState {
    read_ts: Timestamp,
    snapshot: Option<StorageSnapshot>,
    adj_snapshot: Option<StorageSnapshot>,
    write_buffer: WriteBuffer,
    occ_scope: Option<OccScope>,
    merge_adj_ops: Vec<(Vec<u8>, AdjOp)>,
    merge_node_deltas: NodeDeltas,
    merge_counter_deltas: HashMap<Vec<u8>, i64>,
    /// The attempt's stated conditions. Parked with the rest of its state,
    /// because an interactive transaction is one attempt across statements
    /// and a condition stated by the first still binds the last.
    claims: ClaimSet,
    /// Parked with the claims: a schema read by the first statement governs
    /// a write staged by a later one.
    schema_reads: ClaimSet,
    /// Parked for the same reason as the claims: a condition stated by one
    /// statement of an interactive transaction binds the commit of the last.
    expected_versions: Vec<(Partition, Vec<u8>, Option<u64>, ConditionOf)>,
    /// Parked with the conditions they rest on.
    accepted_writes: Vec<Accepted>,
    /// Parked: a record read for update by one statement stays protected
    /// until the commit, after that statement's result is closed.
    protected_reads: rustc_hash::FxHashMap<(Partition, Vec<u8>), StorageSnapshot>,
    /// Parked for the same reason as the claims.
    sought_absent: Vec<SoughtMatch>,
    /// Parked with the buffers it is the size of.
    held_bytes: Option<usize>,
    /// Whether the next statement reads for update
    /// ([`TransactionState::read_for_update`]).
    reading_for_update: bool,
    /// Parked with the claims it stamps: the generation belongs to the
    /// attempt, and the attempt spans the statements.
    schema_generation: u64,
    schema_changed: bool,
    removes_definitions: bool,
    snapshot_pin: Option<SnapshotPin>,
    validate_from: Option<StorageSnapshot>,
    /// Parked: the attempt began once, whatever leads when it goes on.
    opened_in: u64,
    /// Parked with the rest: the transaction stays open between statements.
    open: Option<OpenTransaction>,
    /// Parked: a table one statement created or dropped commits with the
    /// last, a later one writes the tables an earlier one created, and the
    /// set of trees stays held until then.
    #[cfg(feature = "columnar")]
    tables: crate::engine::table_trees::TableTrees,
    /// Parked with the write buffer whose index entries it describes.
    derived: derived::DerivedLedger,
    /// Parked with the write buffer: the removals commit with its writes.
    range_removals: Vec<(Partition, Vec<u8>, Vec<u8>)>,
    /// Parked with the write buffer: they commit with its writes.
    stamped: BTreeMap<(Partition, Vec<u8>), Vec<u8>>,
    /// Parked: a node one statement wrote is checked as the last one leaves
    /// it.
    post_state_checks: Vec<Vec<u8>>,
    /// Parked: the attempt began under them, whatever changed them since.
    judged_under: u64,
    /// Parked: a statement whose writes were cut short by its budget leaves
    /// the attempt unable to commit, whatever statement asks.
    budget_refusal: Option<coordinode_core::budget::BudgetStop>,
    /// Parked with the write buffer whose changes it describes.
    effects: EffectContext,
    /// Parked: every statement of the transaction acts for its principal.
    actor: Option<coordinode_core::access::PrincipalId>,
    /// Parked with the write buffer: they commit in the same unit.
    catalog_changes: Vec<MetadataCommand>,
}

/// Bytes one staged adjacency operand counts for beside its key in
/// [`TransactionState::buffered_bytes`]: the member it adds or removes.
const ADJ_OPERAND: usize = core::mem::size_of::<u64>();

/// The key of a staged write.
type StagedKey = (Partition, Vec<u8>);
type LabelIds = Vec<coordinode_core::schema::label_id::LabelId>;

/// What the running statement paid for the collections of a transaction: all
/// of a list or a table once it grew under its budget and none before, and
/// the nodes it added to the ordered maps. It stays paid until the statement
/// ends, in use or not, and is used again for nothing.
#[derive(Default)]
struct StagingRoom {
    /// Slots of the adjacency operands, the counters and the keys to check
    /// after the last statement.
    adj_slots: usize,
    counter_slots: usize,
    check_slots: usize,
    writes: TreeRoom,
    stamped: TreeRoom,
    node_deltas: TreeRoom,
    node_bases: TreeRoom,
    removed_edges: TreeRoom,
    implications: TreeRoom,
}

/// Bytes a record staged under `prefix` takes besides its value: the key the
/// commit stores carries its timestamp after the prefix.
fn stamped_key(prefix: &[u8]) -> usize {
    prefix.len() + size_of::<u64>()
}

/// The keyed lists a transaction stages in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Staged {
    /// The write buffer.
    Write,
    /// Records the commit stamps with its timestamp.
    Stamped,
}

/// A write reserved and about to be staged.
struct Admitted {
    key: StagedKey,
    /// All that was reserved for it.
    bytes: usize,
    /// Of them, for the map to grow.
    growth: usize,
}

/// The keys of one keyed list the running statement wrote.
type RewrittenKeys = ((Staged, Partition), rustc_hash::FxHashSet<Vec<u8>>);

/// The keys the running statement wrote since it began: what they hold now is
/// its own. A handful of lists at most, so finding one compares a few pairs.
#[derive(Default)]
struct Rewritten(Vec<RewrittenKeys>);

impl Rewritten {
    fn keys(&self, list: Staged, part: Partition) -> Option<&rustc_hash::FxHashSet<Vec<u8>>> {
        let of = (list, part);
        self.0
            .iter()
            .find(|(at, _)| *at == of)
            .map(|(_, keys)| keys)
    }

    fn holds(&self, list: Staged, part: Partition, key: &[u8]) -> bool {
        self.keys(list, part).is_some_and(|keys| keys.contains(key))
    }

    /// The bytes [`Self::note`] allocates for `key`, which is not held yet.
    fn takes(&self, list: Staged, part: Partition, key: &[u8]) -> usize {
        let room = match self.keys(list, part) {
            Some(keys) => table_growth::<Vec<u8>>(keys.len(), keys.capacity()) as usize,
            None => growth_of(&self.0) + table_growth::<Vec<u8>>(0, 0) as usize,
        };
        room + key.len()
    }

    /// Note `key`. Returns the bytes freed by what grew for it.
    fn note(&mut self, list: Staged, part: Partition, key: &[u8]) -> usize {
        let of = (list, part);
        let mut freed = 0;
        let at = match self.0.iter().position(|(at, _)| *at == of) {
            Some(at) => at,
            None => {
                let mut paid = self.0.capacity();
                freed += grow_full(&mut self.0, &mut paid);
                self.0.push((of, rustc_hash::FxHashSet::default()));
                self.0.len() - 1
            }
        };
        let keys = &mut self.0[at].1;
        if keys.len() == keys.capacity() {
            freed += table_bytes::<Vec<u8>>(keys.capacity()) as usize;
            keys.reserve(1);
        }
        keys.insert(key.to_vec());
        freed
    }
}

/// What a transaction held staged when its running statement began, paid for
/// by the statements before.
#[derive(Default)]
struct EarlierWrites {
    rewritten: Rewritten,
    /// The place the first node delta of the running statement takes: every
    /// one before it is theirs.
    deltas: u64,
    /// How many adjacency operands are left of theirs, the first of the list.
    adj_ops: usize,
}

/// Slots a full list of `slots` grows to: twice as many, four at least.
fn grown(slots: usize) -> usize {
    (2 * slots).max(4)
}

/// Bytes the allocation `list` moves to takes when it is full, to hold one
/// more; nothing while it has a free slot.
fn growth_of<T>(list: &Vec<T>) -> usize {
    if list.len() < list.capacity() {
        return 0;
    }
    grown(list.capacity()) * core::mem::size_of::<T>()
}

/// Move a full `list` to the allocation [`growth_of`] told, paid for by now.
/// `paid` is how many slots of the list the running statement paid for: all of
/// them from here on. Returns the bytes of the ones freed it had paid for.
fn grow_full<T>(list: &mut Vec<T>, paid: &mut usize) -> usize {
    if list.len() < list.capacity() {
        return 0;
    }
    let slots = grown(list.capacity());
    list.reserve_exact(slots - list.len());
    debug_assert_eq!(list.capacity(), slots, "the list took more than was paid");
    core::mem::replace(paid, slots) * core::mem::size_of::<T>()
}

/// Put `keys` in order, each once, where they are. A long list is ordered part
/// by part, `budget` asked between them whether to go on.
///
/// # Errors
///
/// The budget's stop: the keys are all there, in some order.
fn order_each_once(
    keys: &mut Vec<Vec<u8>>,
    budget: Option<&coordinode_core::budget::QueryBudget>,
) -> Result<(), coordinode_core::budget::BudgetStop> {
    /// Ordered at once: well within a millisecond.
    const PART: usize = 4096;
    fn order(
        keys: &mut [Vec<u8>],
        budget: &coordinode_core::budget::QueryBudget,
    ) -> Result<(), coordinode_core::budget::BudgetStop> {
        if keys.len() <= PART {
            keys.sort_unstable();
            return Ok(());
        }
        budget.check()?;
        let (before, _, after) = keys.select_nth_unstable(keys.len() / 2);
        order(before, budget)?;
        order(after, budget)
    }
    match budget {
        // Keys written in order, as an import's are, are only looked through.
        Some(budget) if keys.len() > PART => {
            if !keys.is_sorted() {
                order(keys, budget)?;
            }
            budget.check()?;
        }
        _ => keys.sort_unstable(),
    }
    keys.dedup();
    Ok(())
}

/// Take out of `list` what `freed` tells the bytes of, the first `earlier` of
/// it staged by earlier statements. The list keeps its slots. Returns the
/// bytes freed that the running statement paid for.
fn withdraw<T>(
    list: &mut Vec<T>,
    earlier: Option<&mut usize>,
    freed: impl Fn(&T) -> Option<usize>,
) -> usize {
    let theirs = earlier.as_deref().copied().unwrap_or(0);
    let (mut at, mut theirs_gone, mut own) = (0, 0, 0);
    list.retain(|entry| {
        let is_theirs = at < theirs;
        at += 1;
        let Some(bytes) = freed(entry) else {
            return true;
        };
        if is_theirs {
            theirs_gone += 1;
        } else {
            own += bytes;
        }
        false
    });
    if let Some(earlier) = earlier {
        *earlier -= theirs_gone;
    }
    own
}

/// One staged adjacency operand. Kept as a sequence rather than as two sets
/// because an add and a remove of the same member do not commute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdjOp {
    /// Add a member to the posting list.
    Add(u64),
    /// Remove a member from the posting list.
    Remove(u64),
}

/// Turn the staged operands into encoded merge operands, in order.
///
/// A run of consecutive adds on one key becomes one batch operand, which is
/// what the bulk paths stage and what keeps a large insert to one operand
/// rather than thousands. A remove ends the run it is part of, because putting
/// it anywhere else would change what the chain means.
fn encode_staged_adj(ops: &[(Vec<u8>, AdjOp)]) -> Vec<(&[u8], Vec<u8>)> {
    let mut out: Vec<(&[u8], Vec<u8>)> = Vec::new();
    let mut i = 0;
    while i < ops.len() {
        let key = ops[i].0.as_slice();
        match ops[i].1 {
            AdjOp::Add(uid) => {
                let mut uids = vec![uid];
                let mut j = i + 1;
                while let Some((next_key, AdjOp::Add(next))) = ops.get(j).map(|(k, o)| (k, *o)) {
                    if next_key.as_slice() != key {
                        break;
                    }
                    uids.push(next);
                    j += 1;
                }
                out.push((key, encode_add_batch(&uids)));
                i = j;
            }
            AdjOp::Remove(uid) => {
                out.push((key, encode_remove(uid)));
                i += 1;
            }
        }
    }
    out
}

impl TransactionState {
    /// The pinned read timestamp (`start_ts`) of the parked transaction. An
    /// interactive transaction reuses this for every statement so all reads
    /// resolve against the same snapshot (repeatable read).
    pub fn read_ts(&self) -> Timestamp {
        self.read_ts
    }

    /// The storage snapshot the parked transaction's statements read: it
    /// holds what is stamped below it. `read_ts` identifies the attempt and
    /// can be later; this is what was actually seen.
    pub fn snapshot(&self) -> Option<StorageSnapshot> {
        self.snapshot
    }

    /// State a version condition on a transaction that is parked between
    /// statements.
    ///
    /// An interactive transaction spends most of its life here rather than as
    /// a `Transaction`, and a caller that wants to condition its commit has
    /// nowhere else to say so. The condition binds the commit, not the
    /// statement it was stated beside. The caller's form of
    /// [`Transaction::expect_version`]: a record whose commit is not known
    /// refuses it.
    pub fn expect_version(
        &mut self,
        part: Partition,
        key: &[u8],
        expected: Option<u64>,
    ) -> StorageResult<()> {
        if part.is_commutative() {
            return Err(StorageError::InvalidConfig(format!(
                "the {part:?} partition is merge-composed: its rows are folded from \
                 operands, so a write cannot be conditioned on their version"
            )));
        }
        self.expected_versions
            .push((part, key.to_vec(), expected, ConditionOf::Caller));
        Ok(())
    }

    /// Make the next statement read for update, or stop doing so: each
    /// node it reads stays protected until the commit
    /// ([`Transaction::protect_read`]).
    pub fn read_for_update(&mut self, on: bool) {
        self.reading_for_update = on;
    }

    /// Approximate size in bytes of the buffered, uncommitted mutations (the
    /// point write buffer, keys and values, plus the adjacency and node merge
    /// buffers), of the records read for update it protects, and of the
    /// patterns it found no node of. An
    /// interactive transaction caps this against a configured ceiling so a
    /// client that buffers without committing cannot grow leader memory
    /// unbounded.
    ///
    /// Read at once in a transaction that keeps it
    /// ([`Self::keep_buffered_size`]), counted from the buffers in any other.
    pub fn buffered_bytes(&self) -> usize {
        if let Some(held) = self.held_bytes {
            return held;
        }
        let writes: usize = self
            .write_buffer
            .iter()
            .map(|((_, k), v)| k.len() + v.as_ref().map_or(0, Vec::len))
            .sum();
        let adj_ops: usize = self
            .merge_adj_ops
            .iter()
            .map(|(k, _)| k.len() + ADJ_OPERAND)
            .sum();
        let node_deltas: usize = self
            .merge_node_deltas
            .iter()
            .map(|(k, op)| k.len() + op.len())
            .sum();
        let protected: usize = self
            .protected_reads
            .keys()
            .map(|(_, k)| k.len() + size_of::<StorageSnapshot>())
            .sum();
        // Sizes of memory that exists: each fits in usize.
        let sought: usize = self
            .sought_absent
            .iter()
            .map(|pattern| pattern.held_bytes() as usize)
            .sum();
        #[cfg(feature = "columnar")]
        let table_rows = self.tables.staged_bytes();
        #[cfg(not(feature = "columnar"))]
        let table_rows = 0;
        writes + adj_ops + node_deltas + protected + sought + table_rows
    }

    /// Keep [`Self::buffered_bytes`] as the buffers change, from here to the
    /// commit, through every parking and resumption. For a transaction whose
    /// size is asked after each statement: counting it from the buffers would
    /// cost a point read as much as everything written before it. One whose
    /// size nobody asks keeps none.
    pub fn keep_buffered_size(&mut self) {
        self.held_bytes = Some(self.buffered_bytes());
    }
}

impl<'a> Transaction<'a> {
    /// Open a transaction. `oracle: Some` + `snapshot: Some` is the MVCC path;
    /// `oracle: None` is legacy direct-to-engine mode (no snapshot, no buffer).
    pub fn new(
        engine: &'a StorageEngine,
        oracle: Option<&'a TimestampOracle>,
        read_ts: Timestamp,
        snapshot: Option<StorageSnapshot>,
    ) -> Self {
        let term = engine.pending_commits().applied_term();
        Self::new_in_term(engine, oracle, read_ts, snapshot, term)
    }

    /// [`Self::new`] for a caller that chose the view before it opens the
    /// transaction: `term` is
    /// [`PendingCommits::applied_term`](crate::engine::pending::PendingCommits::applied_term)
    /// read before that choice, and the commit holds only under a leader of
    /// that term. A view every commit below is known to have applied under
    /// (the closed bound's) needs no such care: no later write lands beneath
    /// it.
    pub fn new_in_term(
        engine: &'a StorageEngine,
        oracle: Option<&'a TimestampOracle>,
        read_ts: Timestamp,
        snapshot: Option<StorageSnapshot>,
        term: u64,
    ) -> Self {
        let pin = snapshot.and_then(|s| engine.pin_snapshot_at(s));
        Self::with_pin(engine, oracle, read_ts, snapshot, pin, term)
    }

    /// Open a transaction at the latest complete state, its snapshot pinned
    /// in the same step it is taken. See [`Deployment::pin_latest_snapshot`](crate::engine::core::Deployment::pin_latest_snapshot)
    /// for why the two cannot be separate calls.
    #[cfg_attr(feature = "stage-timing", track_caller)]
    pub fn begin(
        engine: &'a StorageEngine,
        oracle: Option<&'a TimestampOracle>,
        read_ts: Timestamp,
    ) -> Self {
        // Before the view: a term that begins between the two is refused.
        let term = engine.pending_commits().applied_term();
        let (snapshot, pin) = engine.pin_latest_view();
        Self::with_pin(engine, oracle, read_ts, Some(snapshot), pin, term)
    }

    /// [`Self::begin`] for a scan of one shard's nodes: its view is not held
    /// below a commit in flight proven to change nothing `scan` reads
    /// ([`StorageEngine::pin_view_for_scan`]), and its writes are validated
    /// from the first commit it may have missed by the same rule, so such a
    /// commit is not taken for one it did not see.
    pub fn begin_for_scan(
        engine: &'a StorageEngine,
        oracle: Option<&'a TimestampOracle>,
        read_ts: Timestamp,
        scan: crate::engine::pending::NodeScan<'_>,
    ) -> Self {
        let term = engine.pending_commits().applied_term();
        let (snapshot, pin) = engine.pin_view_for_scan(scan);
        // Chosen under the admission lock below every commit the scan must
        // wait for: the first of those it may have missed is at the snapshot
        // itself.
        Self::with_pin_validating(
            engine,
            oracle,
            read_ts,
            Some(snapshot),
            pin,
            Some(snapshot),
            term,
        )
    }

    /// [`Self::begin`] reading a view that holds only durable effects
    /// ([`StorageEngine::namespace_durable_view`]),
    /// for a transaction under a read
    /// concern that must not see a write a crash can still take back.
    #[cfg_attr(feature = "stage-timing", track_caller)]
    pub fn begin_durable(
        engine: &'a StorageEngine,
        oracle: Option<&'a TimestampOracle>,
        read_ts: Timestamp,
    ) -> Self {
        let term = engine.pending_commits().applied_term();
        let (snapshot, pin) = engine.pin_durable_view();
        Self::with_pin(engine, oracle, read_ts, Some(snapshot), pin, term)
    }

    fn with_pin(
        engine: &'a StorageEngine,
        oracle: Option<&'a TimestampOracle>,
        read_ts: Timestamp,
        snapshot: Option<StorageSnapshot>,
        snapshot_pin: Option<SnapshotPin>,
        opened_in: u64,
    ) -> Self {
        let validate_from = snapshot.map(|s| Self::first_unseen(engine, s));
        Self::with_pin_validating(
            engine,
            oracle,
            read_ts,
            snapshot,
            snapshot_pin,
            validate_from,
            opened_in,
        )
    }

    /// [`Self::with_pin`] validating its writes from `validate_from`, the
    /// first commit its view may have missed, already known to the caller.
    fn with_pin_validating(
        engine: &'a StorageEngine,
        oracle: Option<&'a TimestampOracle>,
        read_ts: Timestamp,
        snapshot: Option<StorageSnapshot>,
        snapshot_pin: Option<SnapshotPin>,
        validate_from: Option<StorageSnapshot>,
        opened_in: u64,
    ) -> Self {
        Self {
            engine,
            oracle,
            read_ts,
            snapshot,
            adj_snapshot: None,
            write_buffer: WriteBuffer::new(),
            occ_scope: None,
            merge_adj_ops: Vec::new(),
            merge_node_deltas: NodeDeltas::default(),
            merge_counter_deltas: HashMap::new(),
            counter_overflow: None,
            write_budget: None,
            earlier: None,
            room: StagingRoom::default(),
            budget_refusal: None,
            claims: ClaimSet::new(),
            schema_reads: ClaimSet::new(),
            expected_versions: Vec::new(),
            accepted_writes: Vec::new(),
            protected_reads: rustc_hash::FxHashMap::default(),
            sought_absent: Vec::new(),
            held_bytes: None,
            reading_for_update: false,
            schema_generation: engine.schema_generation(),
            schema_changed: false,
            removes_definitions: false,
            snapshot_pin,
            validate_from,
            opened_in,
            open: Some(engine.open_transaction()),
            #[cfg(feature = "columnar")]
            tables: Default::default(),
            derived: derived::DerivedLedger::default(),
            range_removals: Vec::new(),
            stamped: BTreeMap::new(),
            post_state_checks: Vec::new(),
            judged_under: engine.pending_commits().judging_rules(),
            settled_rules: Vec::new(),
            judging_charge: None,
            pressure_exempt: false,
            overlap_wait: None,
            overlap_in_turn: false,
            operation: None,
            actor: None,
            effects: EffectContext::default(),
            catalog_changes: Vec::new(),
        }
    }

    /// Stage the catalog change `command` with this attempt: it commits in
    /// the same log entry as the attempt's writes, at one commit timestamp,
    /// decided where the entry applies, so no state of the store has one
    /// without the other. A revocation that drops a principal from a role's
    /// eligible set and deletes what only it could read is one act this way.
    pub fn stage_catalog_change(&mut self, command: MetadataCommand) {
        self.catalog_changes.push(command);
    }

    /// Stage the grant-catalog change `change` as
    /// [`Self::stage_catalog_change`] does, its names resolved now to the
    /// namespaces and roles it acts on.
    ///
    /// # Errors
    ///
    /// The catalog cannot be read.
    pub fn stage_access_change(
        &mut self,
        change: coordinode_core::txn::proposal::AccessChange,
    ) -> StorageResult<()> {
        let command = crate::engine::access::resolve_change(self.engine.deployment(), change)?;
        self.catalog_changes.push(command);
        Ok(())
    }

    /// Act for `principal`: the commit names it, and is applied only if the
    /// principal holds every right it needs at the commit's place in the
    /// log; otherwise it applies nothing and reports why
    /// ([`StorageError::AccessRefused`]).
    pub fn act_as(&mut self, principal: coordinode_core::access::PrincipalId) {
        self.actor = Some(principal);
    }

    /// The principal this transaction acts for, if it acts for one.
    #[must_use]
    pub fn actor(&self) -> Option<&coordinode_core::access::PrincipalId> {
        self.actor.as_ref()
    }

    /// Carry out client operation `op`, meaning `intent`, with this attempt:
    /// its writes commit together with the operation's record, and only if
    /// no other attempt of the operation has taken effect. When one has, or
    /// the operation cannot be admitted, the commit applies nothing and
    /// reports how the operation stands
    /// ([`CommitError::OperationSettled`]).
    pub fn bind_operation(
        &mut self,
        op: coordinode_core::txn::operation::OperationId,
        intent: coordinode_core::txn::operation::IntentDigest,
    ) {
        self.operation = Some((op, intent));
    }

    /// Whether the bound operation `op` (meaning `intent`) let `attempt`
    /// stand once its unit was applied: the record names `attempt`,
    /// committed or admitted. A record not written yet (a write concern that
    /// does not wait for the apply) does not refuse it.
    fn check_operation(
        &self,
        op: coordinode_core::txn::operation::OperationId,
        intent: coordinode_core::txn::operation::IntentDigest,
        attempt: u64,
    ) -> Result<(), CommitError> {
        use coordinode_core::txn::operation::{OperationOutcome, OperationState, outcome_of};

        use crate::engine::operations::{incarnation_record, operation_record};

        // The record alone answers the common case, that this attempt took
        // effect; the incarnation is read only to classify a refusal.
        let record = operation_record(self.engine, &op)?;
        if let Some(record) = record.as_ref()
            && matches!(
                record.state,
                OperationState::Committed { attempt: theirs, .. } if theirs == attempt
            )
        {
            return Ok(());
        }
        let incarnation = incarnation_record(self.engine, &op.issuer, op.incarnation)?;
        let outcome = outcome_of(&op, incarnation.as_ref(), record.as_ref());
        let admissible = incarnation.is_some_and(|inc| {
            inc.open
                && op.sequence >= inc.retired_below
                && op.sequence - inc.retired_below < inc.window
        });
        if outcome == OperationOutcome::Unknown && admissible {
            return Ok(());
        }
        Err(CommitError::OperationSettled {
            op,
            outcome,
            intent_differs: record.is_some_and(|r| r.intent_differs(&intent)),
        })
    }

    /// The change this transaction has staged to the counter `key` and not
    /// committed yet: what its own reads of the counter add to the stored
    /// value.
    pub fn pending_counter_delta(&self, key: &[u8]) -> i64 {
        self.merge_counter_deltas.get(key).copied().unwrap_or(0)
    }

    /// Have the commit wait up to `wait` for the commits already admitted on
    /// its keys to land, instead of being refused by them, and reserve its
    /// keys meanwhile so later commits queue behind it.
    ///
    /// For a catalog change: every writer of the catalogued object conditions
    /// its commit on the record the change rewrites, so under steady writes
    /// the change would lose to whichever writer came first, every time.
    /// Writers admitted before it land under the old record; writers arriving
    /// while it waits are refused and retry against the new one.
    pub fn wait_for_overlapping_commits(&mut self, wait: std::time::Duration) {
        self.overlap_wait = Some(wait);
    }

    /// [`Self::wait_for_overlapping_commits`] that also waits out another
    /// waiter's reservation on its keys, behind it, instead of being refused
    /// by it: for a statement the database runs again itself, where a
    /// refusal costs a whole run. Once the commits it waited for landed, the
    /// commit is still checked against what they wrote. A wait that runs out
    /// first ends the commit with [`CommitError::Budget`] for its deadline,
    /// not a conflict: nobody refused it.
    pub fn wait_in_turn_for_overlapping_commits(&mut self, wait: std::time::Duration) {
        self.overlap_wait = Some(wait);
        self.overlap_in_turn = true;
    }

    /// Let this transaction commit while storage sheds writes under pressure.
    ///
    /// For metadata whose change is what relieves the pressure, such as
    /// ending a consumer registration that holds history back: refusing it
    /// would keep the bytes the refusal is meant to free.
    pub fn exempt_from_write_pressure(&mut self) {
        self.pressure_exempt = true;
    }

    /// Charge what this transaction stages from now on to `budget`, the
    /// running statement's: each staged write reserves its bytes, for the
    /// rest of the statement, before it is buffered. What it paid for
    /// a write replaced or withdrawn is given back when that is freed; what an
    /// earlier statement staged was paid from another budget, and gives this
    /// one nothing. `None` charges nothing.
    pub fn charge_writes_to(
        &mut self,
        budget: Option<std::sync::Arc<coordinode_core::budget::QueryBudget>>,
    ) {
        let same = match (&self.write_budget, &budget) {
            (Some(held), Some(set)) => std::sync::Arc::ptr_eq(held, set),
            _ => false,
        };
        if !same {
            let staged = !self.write_buffer.is_empty()
                || !self.stamped.is_empty()
                || !self.merge_node_deltas.is_empty()
                || !self.merge_adj_ops.is_empty();
            self.earlier = (staged && budget.is_some()).then(|| EarlierWrites {
                deltas: self.merge_node_deltas.next_place(),
                adj_ops: self.merge_adj_ops.len(),
                ..EarlierWrites::default()
            });
            let effects = &self.effects;
            self.room = StagingRoom {
                writes: TreeRoom::found::<StagedKey, Option<Vec<u8>>>(self.write_buffer.len()),
                stamped: TreeRoom::found::<StagedKey, Vec<u8>>(self.stamped.len()),
                node_deltas: TreeRoom::found::<Vec<u8>, Vec<u8>>(self.merge_node_deltas.len()),
                node_bases: TreeRoom::found::<Vec<u8>, LabelIds>(effects.nodes.len()),
                removed_edges: TreeRoom::found::<Vec<u8>, ()>(effects.removed_edges.len()),
                implications: TreeRoom::found::<coordinode_core::schema::label_id::LabelId, LabelIds>(
                    effects.implications.len(),
                ),
                ..StagingRoom::default()
            };
            #[cfg(feature = "columnar")]
            self.tables.pay_rows_anew();
        }
        self.write_budget = budget;
    }

    /// Charge `bytes` of scratch the caller is about to allocate for the
    /// writes it stages to the budget [`Self::charge_writes_to`] set, for
    /// the rest of the statement, as a staged write is charged; nothing
    /// without one.
    ///
    /// # Errors
    ///
    /// The budget's refusal, after which every later write is refused too.
    pub fn charge_scratch(
        &mut self,
        bytes: usize,
    ) -> Result<(), coordinode_core::budget::BudgetStop> {
        self.admit_staged(bytes)
    }

    /// The budget [`Self::charge_writes_to`] set, for memory a caller holds
    /// only while it stages writes: it charges that memory there and releases
    /// the charge when the memory is freed.
    pub fn write_budget(&self) -> Option<std::sync::Arc<coordinode_core::budget::QueryBudget>> {
        self.write_budget.clone()
    }

    /// The refusal that stopped staging, when a write did not fit the
    /// statement's budget. Nothing was staged after it; commit refuses.
    pub fn budget_refusal(&self) -> Option<coordinode_core::budget::BudgetStop> {
        self.budget_refusal
    }

    /// Reserve `bytes` a write is about to stage. After a refusal every
    /// later write is refused as well, so nothing past it is staged.
    fn admit_staged(&mut self, bytes: usize) -> Result<(), coordinode_core::budget::BudgetStop> {
        if let Some(stop) = self.budget_refusal {
            return Err(stop);
        }
        let Some(budget) = &self.write_budget else {
            return Ok(());
        };
        // The size of memory about to exist fits in u64.
        match budget.reserve(bytes as u64) {
            Ok(charge) => {
                charge.keep_until_query_ends();
                Ok(())
            }
            Err(stop) => {
                self.budget_refusal = Some(stop);
                Err(stop)
            }
        }
    }

    /// Buffer one more adjacency operand of `adj_key`, paid for with the
    /// growth of a full list before either is allocated. A refused one is
    /// recorded and fails the statement and the commit.
    fn stage_adj_op(&mut self, adj_key: &[u8], op: AdjOp) {
        let bytes = growth_of(&self.merge_adj_ops) + adj_key.len();
        if self.admit_staged(bytes).is_err() {
            return;
        }
        if self.write_budget.is_some() {
            let freed = grow_full(&mut self.merge_adj_ops, &mut self.room.adj_slots);
            self.give_back(freed);
        }
        if let Some(held) = &mut self.held_bytes {
            *held += adj_key.len() + ADJ_OPERAND;
        }
        self.merge_adj_ops.push((adj_key.to_vec(), op));
    }

    /// Give back `bytes` paid for memory just freed.
    fn give_back(&self, bytes: usize) {
        if let Some(budget) = &self.write_budget {
            // The size of memory that was held fits in u64.
            budget.give_back_kept(bytes as u64);
        }
    }

    /// Reserve `bytes` for a write of `key` about to be staged in `list`,
    /// what telling it from an earlier statement's takes, and the nodes the
    /// map makes for it. A refused write leaves nothing reserved.
    fn admit_write(
        &mut self,
        list: Staged,
        part: Partition,
        key: &[u8],
        bytes: usize,
    ) -> Result<Admitted, coordinode_core::budget::BudgetStop> {
        let told = match &self.earlier {
            Some(earlier) if !earlier.rewritten.holds(list, part, key) => {
                earlier.rewritten.takes(list, part, key)
            }
            _ => 0,
        };
        self.admit_staged(bytes + told)?;
        let key = (part, key.to_vec());
        let growth = self.map_growth(list, &key);
        if growth > 0
            && let Err(stop) = self.admit_staged(growth)
        {
            self.give_back(bytes + told);
            return Err(stop);
        }
        Ok(Admitted {
            key,
            bytes: bytes + told + growth,
            growth,
        })
    }

    /// Bytes the map of `list` allocates to hold `key` too. The map is
    /// searched for it only when one more key would need them.
    fn map_growth(&self, list: Staged, key: &StagedKey) -> usize {
        if self.write_budget.is_none() {
            return 0;
        }
        let (growth, held) = match list {
            Staged::Write => {
                let len = self.write_buffer.len();
                let growth = self.room.writes.growth::<StagedKey, Option<Vec<u8>>>(len);
                (growth, growth > 0 && self.write_buffer.contains_key(key))
            }
            Staged::Stamped => {
                let len = self.stamped.len();
                let growth = self.room.stamped.growth::<StagedKey, Vec<u8>>(len);
                (growth, growth > 0 && self.stamped.contains_key(key))
            }
        };
        if held { 0 } else { growth }
    }

    /// Note that the write of `key` in `list` is the running statement's from
    /// now on. Returns whether the one it replaces, if any, was already.
    fn take_over(&mut self, list: Staged, part: Partition, key: &[u8]) -> bool {
        let freed = match &mut self.earlier {
            Some(earlier) if !earlier.rewritten.holds(list, part, key) => {
                earlier.rewritten.note(list, part, key)
            }
            _ => return true,
        };
        self.give_back(freed);
        false
    }

    /// Make the value of an admitted write, `len` bytes of the reserved ones
    /// being its own: one `encode` failed to make is not staged, and all that
    /// was reserved for it is given back.
    fn encode_admitted<E>(
        &self,
        admitted: &Admitted,
        len: usize,
        encode: impl FnOnce(usize) -> Result<Vec<u8>, E>,
    ) -> Result<Vec<u8>, E> {
        let value = encode(len).inspect_err(|_| self.give_back(admitted.bytes))?;
        debug_assert!(value.capacity() <= len, "the value outgrew what was paid");
        if value.capacity() < len {
            self.give_back(len - value.capacity());
        }
        Ok(value)
    }

    /// Buffer the write of `value` that was `admitted`.
    fn stage_write(&mut self, admitted: Admitted, value: Option<Vec<u8>>) {
        let Admitted { key, growth, .. } = admitted;
        let paid = self.take_over(Staged::Write, key.0, &key.1);
        let key_len = key.1.len();
        let value_len = value.as_ref().map_or(0, Vec::len);
        let replaced = self.write_buffer.insert(key, value);
        if let Some(held) = &mut self.held_bytes {
            *held += value_len;
            match &replaced {
                None => *held += key_len,
                // The key was counted with what it held until now.
                Some(old) => *held -= old.as_ref().map_or(0, Vec::len),
            }
        }
        match replaced {
            None => self.room.writes.add(growth),
            Some(old) => {
                let held = old.as_ref().map_or(0, Vec::capacity);
                // Freed before its room is anyone else's.
                drop(old);
                if paid {
                    self.give_back(key_len + held);
                }
            }
        }
    }

    /// The first sequence number a view at `snapshot` may have missed writes
    /// at: the oldest commit still in flight at or below it, else the
    /// snapshot itself. A commit in flight has its number but not its effect,
    /// so a read now cannot see it, and it lands below the snapshot later.
    ///
    /// Only the commits a view of the engine's namespace can see count: a
    /// commit confined to another namespace writes nothing this attempt read
    /// or writes, so it cannot be a write the view missed.
    fn first_unseen(engine: &StorageEngine, snapshot: StorageSnapshot) -> StorageSnapshot {
        engine
            .pending_commits()
            .snapshot_floor_in(engine.view_scope(), || snapshot)
    }

    /// Whose views this attempt's complete unit can change, decided from
    /// everything staged before it is admitted. Every row of the unit is the
    /// engine's namespace's (the unit names it first), so it is confined to
    /// that namespace unless it also changes state the deployment holds for
    /// every namespace: a command of the deployment's catalog, or a write to
    /// a deployment partition. The operation binding it carries is read only by the
    /// operation's own resolution, from the deployment's present state, so
    /// it changes no namespace's view. An engine bound to no namespace writes
    /// the deployment's state alone.
    fn effect_owner(&self) -> crate::engine::pending::EffectOwner {
        use crate::engine::pending::{EffectOwner, ViewScope};
        let ViewScope::Namespace(namespace) = self.engine.view_scope() else {
            return EffectOwner::Shared;
        };
        // A catalog command decided in this namespace's Schema tree (a
        // field or label binding) stays this namespace's; one of the
        // deployment's catalog is shared.
        let shared = self
            .catalog_changes
            .iter()
            .any(|command| Partition::from(command.partition()).is_deployment())
            || self
                .write_buffer
                .keys()
                .any(|(part, _)| part.is_deployment())
            || self.stamped.keys().any(|(part, _)| part.is_deployment())
            || self
                .range_removals
                .iter()
                .any(|(part, _, _)| part.is_deployment());
        if shared {
            EffectOwner::Shared
        } else {
            EffectOwner::Namespace(namespace)
        }
    }

    /// The snapshot this transaction reads at, if it reads at one.
    pub fn snapshot(&self) -> Option<StorageSnapshot> {
        self.snapshot
    }

    /// Whether the history at this transaction's snapshot is protected.
    #[cfg(test)]
    pub(crate) fn snapshot_pinned(&self) -> bool {
        self.snapshot_pin.is_some()
    }

    /// Consume the transaction, returning its borrow-free owned state.
    ///
    /// The `engine` / `oracle` borrows are dropped; everything that defines
    /// the transaction's progress — the pinned `read_ts` + snapshots, the
    /// read-your-own-writes write buffer, the OCC read-set, and the adjacency
    /// / node merge buffers — is moved out. Pair with [`Self::resume`] to park
    /// an interactive multi-statement transaction in a leader-local
    /// registry between statements and rebuild it for the next statement, so
    /// the snapshot and accumulated buffers persist while the `Transaction`
    /// itself stays a short-lived borrow.
    pub fn into_state(self) -> TransactionState {
        TransactionState {
            read_ts: self.read_ts,
            snapshot: self.snapshot,
            adj_snapshot: self.adj_snapshot,
            write_buffer: self.write_buffer,
            occ_scope: self.occ_scope,
            merge_adj_ops: self.merge_adj_ops,
            claims: self.claims,
            schema_reads: self.schema_reads,
            expected_versions: self.expected_versions,
            accepted_writes: self.accepted_writes,
            protected_reads: self.protected_reads,
            sought_absent: self.sought_absent,
            held_bytes: self.held_bytes,
            reading_for_update: self.reading_for_update,
            schema_generation: self.schema_generation,
            schema_changed: self.schema_changed,
            removes_definitions: self.removes_definitions,
            merge_node_deltas: self.merge_node_deltas,
            merge_counter_deltas: self.merge_counter_deltas,
            snapshot_pin: self.snapshot_pin,
            validate_from: self.validate_from,
            opened_in: self.opened_in,
            open: self.open,
            #[cfg(feature = "columnar")]
            tables: self.tables,
            derived: self.derived,
            range_removals: self.range_removals,
            stamped: self.stamped,
            post_state_checks: self.post_state_checks,
            judged_under: self.judged_under,
            budget_refusal: self.budget_refusal,
            effects: self.effects,
            actor: self.actor,
            catalog_changes: self.catalog_changes,
        }
    }

    /// Extract the transaction's owned state into a [`TransactionState`]
    /// without consuming the transaction — the buffers are drained
    /// (`mem::take`) and the snapshots/`read_ts` copied, leaving the
    /// transaction valid but empty. Used to park an interactive transaction's
    /// progress mid-flow (when the transaction lives inside a borrowed
    /// `ExecutionContext` that cannot be moved out). Pair with
    /// [`Self::resume`].
    pub fn take_state(&mut self) -> TransactionState {
        TransactionState {
            read_ts: self.read_ts,
            snapshot: self.snapshot,
            adj_snapshot: self.adj_snapshot,
            write_buffer: std::mem::take(&mut self.write_buffer),
            occ_scope: self.occ_scope.take(),
            merge_adj_ops: std::mem::take(&mut self.merge_adj_ops),
            claims: std::mem::take(&mut self.claims),
            schema_reads: std::mem::take(&mut self.schema_reads),
            expected_versions: std::mem::take(&mut self.expected_versions),
            accepted_writes: std::mem::take(&mut self.accepted_writes),
            protected_reads: std::mem::take(&mut self.protected_reads),
            sought_absent: std::mem::take(&mut self.sought_absent),
            held_bytes: self.held_bytes.take(),
            reading_for_update: self.reading_for_update,
            schema_generation: self.schema_generation,
            schema_changed: std::mem::take(&mut self.schema_changed),
            removes_definitions: std::mem::take(&mut self.removes_definitions),
            merge_node_deltas: std::mem::take(&mut self.merge_node_deltas),
            merge_counter_deltas: std::mem::take(&mut self.merge_counter_deltas),
            snapshot_pin: self.snapshot_pin.take(),
            validate_from: self.validate_from,
            opened_in: self.opened_in,
            open: self.open.take(),
            #[cfg(feature = "columnar")]
            tables: std::mem::take(&mut self.tables),
            derived: std::mem::take(&mut self.derived),
            range_removals: std::mem::take(&mut self.range_removals),
            stamped: std::mem::take(&mut self.stamped),
            post_state_checks: std::mem::take(&mut self.post_state_checks),
            judged_under: self.judged_under,
            budget_refusal: self.budget_refusal.take(),
            effects: std::mem::take(&mut self.effects),
            actor: self.actor.clone(),
            catalog_changes: std::mem::take(&mut self.catalog_changes),
        }
    }

    /// Rebuild a transaction around parked [`TransactionState`] with freshly
    /// supplied `engine` / `oracle` borrows — the resume side of
    /// [`Self::into_state`] / [`Self::take_state`]. The pinned `read_ts` +
    /// snapshots carry over, so every statement of an interactive transaction
    /// reads the same MVCC snapshot (repeatable read across the transaction).
    pub fn resume(
        engine: &'a StorageEngine,
        oracle: Option<&'a TimestampOracle>,
        state: TransactionState,
    ) -> Self {
        Self {
            engine,
            oracle,
            read_ts: state.read_ts,
            snapshot: state.snapshot,
            adj_snapshot: state.adj_snapshot,
            write_buffer: state.write_buffer,
            occ_scope: state.occ_scope,
            merge_adj_ops: state.merge_adj_ops,
            counter_overflow: None,
            // Charged per statement: the next one names its own budget.
            write_budget: None,
            earlier: None,
            room: StagingRoom::default(),
            budget_refusal: state.budget_refusal,
            claims: state.claims,
            schema_reads: state.schema_reads,
            expected_versions: state.expected_versions,
            accepted_writes: state.accepted_writes,
            protected_reads: state.protected_reads,
            sought_absent: state.sought_absent,
            held_bytes: state.held_bytes,
            reading_for_update: state.reading_for_update,
            schema_generation: state.schema_generation,
            schema_changed: state.schema_changed,
            removes_definitions: state.removes_definitions,
            merge_node_deltas: state.merge_node_deltas,
            merge_counter_deltas: state.merge_counter_deltas,
            snapshot_pin: state.snapshot_pin,
            validate_from: state.validate_from,
            opened_in: state.opened_in,
            open: state.open,
            #[cfg(feature = "columnar")]
            tables: state.tables,
            derived: state.derived,
            range_removals: state.range_removals,
            stamped: state.stamped,
            post_state_checks: state.post_state_checks,
            judged_under: state.judged_under,
            settled_rules: Vec::new(),
            judging_charge: None,
            pressure_exempt: false,
            overlap_wait: None,
            overlap_in_turn: false,
            operation: None,
            actor: state.actor,
            effects: state.effects,
            catalog_changes: state.catalog_changes,
        }
    }

    /// Stage a row of the `STORAGE COLUMNAR` table `table`, declared as
    /// `label` in this transaction's view. It commits in the transaction's
    /// unit beside its other writes, at the same timestamp, or not at all;
    /// until then only this transaction reads it ([`Self::table_for_each`]).
    /// The engine's set of trees is held from the first such row until the
    /// transaction's last state drops, so a capture never takes part of the
    /// unit.
    ///
    /// # Errors
    ///
    /// [`StorageError::TableTreeMissing`] when the table has no tree,
    /// [`StorageError::TableCreatedSinceRead`] when its tree belongs to a
    /// table another transaction created under the name after this one's
    /// snapshot, or the budget's refusal: nothing is staged.
    #[cfg(feature = "columnar")]
    pub fn put_table_row(
        &mut self,
        (table, label): (&str, coordinode_core::schema::label_id::LabelId),
        key: Vec<u8>,
        value: Vec<u8>,
    ) -> StorageResult<()> {
        let growth = match self.write_budget {
            Some(_) => self.tables.row_growth((table, label), &key),
            None => 0,
        };
        self.admit_staged(growth + key.capacity() + value.capacity())?;
        let (key_len, value_len) = (key.len(), value.len());
        let replaced = self.tables.stage_row(
            self.engine,
            self.read_ts.as_raw(),
            (table, label),
            (key, value),
            growth,
        )?;
        if let Some(held) = &mut self.held_bytes {
            *held += value_len;
            match replaced {
                None => *held += key_len,
                Some(replaced) => *held -= replaced.len(),
            }
        }
        Ok(())
    }

    /// The rows of the `STORAGE COLUMNAR` table `table`, declared as `label`
    /// in this transaction's view, handed to `visit` in key order: those
    /// committed at `snapshot`
    /// ([`StorageEngine::columnar_for_each`]) and those this transaction
    /// staged ([`Self::put_table_row`]), which replace a committed row of
    /// their key.
    ///
    /// # Errors
    ///
    /// As [`StorageEngine::columnar_for_each`].
    #[cfg(feature = "columnar")]
    pub fn table_for_each<E>(
        &self,
        (table, label): (&str, coordinode_core::schema::label_id::LabelId),
        snapshot: Timestamp,
        budget: &coordinode_core::budget::QueryBudget,
        mut visit: impl FnMut(&[u8], &[u8]) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<StorageError> + From<coordinode_core::budget::BudgetStop>,
    {
        let mut own = self.tables.rows_of(table, label).peekable();
        self.engine.columnar_for_each(
            (table, label),
            snapshot.as_raw(),
            budget,
            |key, value| {
                while let Some((own_key, own_value)) = own.next_if(|(k, _)| *k < key) {
                    budget.work(1)?;
                    visit(own_key, own_value)?;
                }
                match own.next_if(|(k, _)| *k == key) {
                    Some((own_key, own_value)) => visit(own_key, own_value),
                    None => visit(key, value),
                }
            },
        )?;
        for (key, value) in own {
            budget.work(1)?;
            visit(key, value)?;
        }
        Ok(())
    }

    /// Whether this transaction staged rows of `STORAGE COLUMNAR` tables.
    fn stages_table_rows(&self) -> bool {
        #[cfg(feature = "columnar")]
        {
            self.tables.has_rows()
        }
        #[cfg(not(feature = "columnar"))]
        false
    }

    /// Create the tree of the `STORAGE COLUMNAR` table `table`, whose
    /// declaration this transaction staged. It exists before the commit, so
    /// the set of trees is held until the transaction ends; its later rows go
    /// into that tree and into no other made under the name, one the
    /// transaction dropped included. The tree is removed when the transaction
    /// does not commit.
    ///
    /// # Errors
    ///
    /// [`StorageError::Conflict`] when another transaction declared a table
    /// of the name, or is creating one; the tree cannot be made.
    #[cfg(feature = "columnar")]
    pub fn create_table_tree(&mut self, table: &str) -> StorageResult<()> {
        self.tables.create(self.engine, table, &self.write_buffer)?;
        if self.oracle.is_none() {
            // Its declaration is in force as it was written.
            self.tables.settle(self.engine);
        }
        Ok(())
    }

    /// Drop the tree of the `STORAGE COLUMNAR` table `table` whose drop this
    /// transaction staged: it is removed once the commit is decided, and
    /// stays, every row in it, when the transaction does not commit.
    ///
    /// # Errors
    ///
    /// The catalog cannot be read, or a tree this transaction itself created
    /// cannot be removed.
    #[cfg(feature = "columnar")]
    pub fn drop_table_tree(&mut self, table: &str) -> StorageResult<()> {
        self.tables.drop_table(
            self.engine,
            table,
            &self.write_buffer,
            self.held_bytes.as_mut(),
        )?;
        if self.oracle.is_none() {
            self.tables.settle(self.engine);
        }
        Ok(())
    }

    /// Whether this transaction creates or drops `STORAGE COLUMNAR` tables.
    fn changes_tables(&self) -> bool {
        #[cfg(feature = "columnar")]
        {
            !self.tables.is_empty()
        }
        #[cfg(not(feature = "columnar"))]
        false
    }

    /// The read timestamp this transaction is pinned at.
    pub fn read_ts(&self) -> Timestamp {
        self.read_ts
    }

    /// Whether this transaction is in MVCC mode (vs legacy direct-to-engine).
    pub fn is_mvcc(&self) -> bool {
        self.oracle.is_some()
    }

    /// Lazily create the OCC read-set scope, pinned at `read_ts`. Legacy mode
    /// (no oracle) has no scope and tracks nothing. Exposed to callers above
    /// that track reads they performed through their own fast path (e.g. a
    /// parallel sub-context that merges its read-set in afterwards).
    pub fn ensure_occ_scope(&mut self) -> Option<&OccScope> {
        if self.oracle.is_some() && self.occ_scope.is_none() {
            self.occ_scope = Some(
                self.engine
                    .scoped_coordinator()
                    .occ_scope_at(self.read_ts.as_raw()),
            );
        }
        self.occ_scope.as_ref()
    }

    /// MVCC-aware read: write buffer (read-your-own-writes, not OCC-tracked) →
    /// snapshot read (OCC-tracked) → legacy direct read.
    pub fn get(&mut self, part: Partition, key: &[u8]) -> StorageResult<Option<Vec<u8>>> {
        // Reads are NOT tracked for conflict detection: the default level
        // conflicts on writes only (write-set first-committer-wins at commit),
        // so recording every read here would be a per-read allocation into a
        // mutex-guarded set that commit never consults. Read-dependency
        // conflicts are the opt-in serializable level's and FOR UPDATE's job,
        // which re-introduce tracking selectively through `ensure_occ_scope`.
        // One copy, straight from where the value is held into the result.
        self.read_with(part, key, |v| v.map(<[u8]>::to_vec))
    }

    /// Whether the statement running now reads for update
    /// ([`TransactionState::read_for_update`]).
    #[must_use]
    pub fn reads_for_update(&self) -> bool {
        self.reading_for_update
    }

    /// Protect the record at `key`, which this transaction's writes depend on
    /// without writing it: a node a statement reading for update yielded, or
    /// the edge instance that keeps a neighbour after another is deleted. The
    /// commit is refused when it was written after the view the read came
    /// from, whether before the read or after it. A record protected again
    /// keeps the earliest such point. Records of the other partitions are not
    /// protected, and a transaction writing straight to the engine has no
    /// view to protect from.
    pub fn protect_read(&mut self, part: Partition, key: &[u8]) {
        if !matches!(part, Partition::Node | Partition::EdgeProp) || self.oracle.is_none() {
            return;
        }
        self.protect_key(part, key.to_vec());
    }

    /// Protect `key` from the view on; whether it was not protected before.
    fn protect_key(&mut self, part: Partition, key: Vec<u8>) -> bool {
        use std::collections::hash_map::Entry;

        let from = self
            .validate_from
            .or(self.snapshot)
            .unwrap_or_else(|| self.read_ts.as_raw());
        let len = key.len();
        match self.protected_reads.entry((part, key)) {
            Entry::Occupied(mut earliest) => {
                let earliest = earliest.get_mut();
                *earliest = (*earliest).min(from);
                false
            }
            Entry::Vacant(entry) => {
                entry.insert(from);
                if let Some(held) = &mut self.held_bytes {
                    *held += len + size_of::<StorageSnapshot>();
                }
                true
            }
        }
    }

    /// Whether what this transaction's view shows under `key` of `part` is
    /// from a commit that was still in flight when the view was taken: two
    /// reads of it may have seen the key before that commit landed and after.
    /// A transaction that writes `key` too is refused at its commit then.
    ///
    /// # Errors
    ///
    /// The store could not be read.
    pub fn written_in_flight(&self, part: Partition, key: &[u8]) -> StorageResult<bool> {
        match (self.validate_from, self.snapshot) {
            (Some(from), Some(view)) if from < view => {
                self.engine.written_between(part, key, from, view)
            }
            // Nothing was in flight below the view, or there is none.
            _ => Ok(false),
        }
    }

    /// The value of `key` in `part` as this transaction sees it, handed to
    /// `read` where it is held instead of copied out: a value this
    /// transaction wrote (`None` for one it deleted), else the snapshot's,
    /// else the latest one. Untracked, as [`Self::get`] and
    /// [`Self::read_untracked`] are. What decodes a stored value reads it
    /// here, with no copy of it made only to be dropped.
    ///
    /// # Errors
    ///
    /// A storage failure.
    pub fn read_with<R>(
        &self,
        part: Partition,
        key: &[u8],
        read: impl FnOnce(Option<&[u8]>) -> R,
    ) -> StorageResult<R> {
        self.read_record_with(part, key, |record: Option<(&[u8], ())>| {
            read(record.map(|(value, ())| value))
        })
    }

    /// `revision` as a reader of this transaction is told it. Without a
    /// snapshot none is told, in every form of read: whether the latest
    /// value comes from the cache, which keeps no stamp, or from the tree is
    /// not the reader's to see.
    #[inline]
    fn told_revision(&self, revision: u64) -> u64 {
        if self.snapshot.is_some() {
            revision
        } else {
            crate::engine::UNKNOWN_REVISION
        }
    }

    /// [`Self::read_with`] handing `read` what `S` keeps of the value's
    /// revision beside it, taken from the same bytes. A value this
    /// transaction wrote has no revision yet, and one read without a
    /// snapshot names none: both are [`crate::engine::UNKNOWN_REVISION`].
    ///
    /// # Errors
    ///
    /// A storage failure.
    #[inline]
    pub fn read_record_with<S: KeepRevision, R>(
        &self,
        part: Partition,
        key: &[u8],
        read: impl FnOnce(Option<(&[u8], S)>) -> R,
    ) -> StorageResult<R> {
        let unknown = || S::keep(|| crate::engine::UNKNOWN_REVISION);
        // Read-your-own-writes: a value this transaction wrote shadows storage
        // and is deliberately NOT added to the OCC read-set (you cannot
        // conflict with yourself).
        if let Some(buffered) = written_at(&self.write_buffer, part, key) {
            return Ok(read(buffered.as_deref().map(|value| (value, unknown()))));
        }
        match self.snapshot {
            Some(snap) => self
                .engine
                .with_snapshot_record(&snap, part, key, |record| {
                    read(record.map(|(value, revision)| (value, S::keep(|| revision))))
                }),
            None => self.engine.with_latest_value(part, key, |value| {
                read(value.map(|value| (value, unknown())))
            }),
        }
    }

    /// MVCC-aware write: buffers for atomic flush at commit. Legacy mode writes
    /// straight to the engine.
    pub fn put(&mut self, part: Partition, key: &[u8], value: &[u8]) -> StorageResult<()> {
        if self.oracle.is_some() {
            let bytes = key.len() + value.len();
            let admitted = self.admit_write(Staged::Write, part, key, bytes)?;
            self.stage_write(admitted, Some(value.to_vec()));
            Ok(())
        } else {
            self.engine.put(part, key, value)
        }
    }

    /// [`Self::put`] of a value of at most `len` bytes that does not exist yet:
    /// `encode` makes it once it is paid for, and what it made is staged
    /// itself, not a copy of it.
    ///
    /// # Errors
    ///
    /// The budget's refusal, before `encode` is called; what `encode`
    /// failed with; a storage failure.
    pub fn put_encoded<E: From<StorageError>>(
        &mut self,
        part: Partition,
        key: &[u8],
        len: usize,
        encode: impl FnOnce(usize) -> Result<Vec<u8>, E>,
    ) -> Result<(), E> {
        if self.oracle.is_none() {
            return Ok(self.engine.put(part, key, &encode(len)?)?);
        }
        let admitted = self
            .admit_write(Staged::Write, part, key, key.len() + len)
            .map_err(StorageError::from)?;
        let value = self.encode_admitted(&admitted, len, encode)?;
        self.stage_write(admitted, Some(value));
        Ok(())
    }

    /// Stage `value` under `prefix` followed by this attempt's commit
    /// timestamp, big-endian, which the commit appends: a record keyed by
    /// the commit that wrote it, unique to it and never written again by
    /// another. Staging `prefix` again replaces the value: one commit
    /// writes one record under it. The record is not read back by this
    /// attempt, and its key is not a write conflict: no other commit can
    /// write it.
    ///
    /// # Errors
    ///
    /// [`StorageError::NoCommitTimestamp`] for a transaction writing
    /// straight to the engine, which commits at no timestamp; the budget's
    /// refusal.
    pub fn put_stamped(
        &mut self,
        part: Partition,
        prefix: &[u8],
        value: &[u8],
    ) -> StorageResult<()> {
        self.put_stamped_encoded(part, prefix, value.len(), |_| Ok(value.to_vec()))
    }

    /// [`Self::put_stamped`] of a value of at most `len` bytes that does not
    /// exist yet, made and staged as [`Self::put_encoded`] does.
    ///
    /// # Errors
    ///
    /// As [`Self::put_stamped`], before `encode` is called, or what it
    /// failed with.
    pub fn put_stamped_encoded<E: From<StorageError>>(
        &mut self,
        part: Partition,
        prefix: &[u8],
        len: usize,
        encode: impl FnOnce(usize) -> Result<Vec<u8>, E>,
    ) -> Result<(), E> {
        if self.oracle.is_none() {
            return Err(StorageError::NoCommitTimestamp.into());
        }
        let stored = stamped_key(prefix);
        let admitted = self
            .admit_write(Staged::Stamped, part, prefix, stored + len)
            .map_err(StorageError::from)?;
        let value = self.encode_admitted(&admitted, len, encode)?;
        let paid = self.take_over(Staged::Stamped, part, prefix);
        match self.stamped.insert(admitted.key, value) {
            None => self.room.stamped.add(admitted.growth),
            Some(old) => {
                let held = old.capacity();
                // Freed before its room is anyone else's.
                drop(old);
                if paid {
                    self.give_back(stored + held);
                }
            }
        }
        Ok(())
    }

    /// What this attempt staged with [`Self::put_stamped`] under key
    /// prefixes of `part` starting with `prefix`, as `(staged prefix,
    /// value)` in key order: the records it will write, before its commit
    /// gives them their timestamp. How a writer composes its own earlier
    /// staging, which a read of the store does not show it.
    pub fn staged_stamped<'s>(
        &'s self,
        part: Partition,
        prefix: &'s [u8],
    ) -> impl Iterator<Item = (&'s [u8], &'s [u8])> + 's {
        self.stamped
            .range((part, prefix.to_vec())..)
            .take_while(move |((p, key), _)| *p == part && key.starts_with(prefix))
            .map(|((_, key), value)| (key.as_slice(), value.as_slice()))
    }

    /// Withdraw what this attempt staged under `prefix` of `part` with
    /// [`Self::put_stamped`]: the commit writes nothing there. Returns
    /// whether something was staged.
    pub fn unstage_stamped(&mut self, part: Partition, prefix: &[u8]) -> bool {
        let len = self.stamped.len();
        let Some(old) = self.stamped.remove(&(part, prefix.to_vec())) else {
            return false;
        };
        self.room.stamped.remove::<StagedKey, Vec<u8>>(len);
        let held = old.capacity();
        // Freed before its room is anyone else's.
        drop(old);
        // One an earlier statement staged leaves its key not rewritten: the
        // next write there replaces nothing.
        if self
            .earlier
            .as_ref()
            .is_none_or(|earlier| earlier.rewritten.holds(Staged::Stamped, part, prefix))
        {
            self.give_back(stamped_key(prefix) + held);
        }
        true
    }

    /// MVCC-aware delete: buffers a tombstone for atomic flush. Legacy mode
    /// deletes straight from the engine.
    pub fn delete(&mut self, part: Partition, key: &[u8]) -> StorageResult<()> {
        if self.oracle.is_some() {
            let admitted = self.admit_write(Staged::Write, part, key, key.len())?;
            self.stage_write(admitted, None);
            Ok(())
        } else {
            self.engine.delete(part, key)
        }
    }

    /// Remove every key in `[start, end)` of `part` with this attempt's
    /// commit, in one unit with its other writes. Legacy mode removes
    /// straight from the engine.
    ///
    /// For DDL that drops a whole key family together with the catalog
    /// record that owns it. The attempt neither reads nor writes inside a
    /// range it removes: its reads would still see the range as stored.
    pub fn remove_range(&mut self, part: Partition, start: &[u8], end: &[u8]) -> StorageResult<()> {
        if self.oracle.is_some() {
            self.range_removals
                .push((part, start.to_vec(), end.to_vec()));
            Ok(())
        } else {
            self.engine.remove_range(part, start, end)
        }
    }

    /// Record that the writer checks node `key` as this attempt leaves it
    /// before the commit: a condition on the final state, which a check at
    /// each intermediate write would refuse wrongly. Kept across the
    /// statements of an interactive transaction. A key recorded twice is
    /// recorded twice: the bulk write path pays a push, not a search. A key
    /// the budget refuses fails the statement and the commit.
    pub fn note_post_state_check(&mut self, key: &[u8]) {
        let bytes = growth_of(&self.post_state_checks) + key.len();
        if self.admit_staged(bytes).is_err() {
            return;
        }
        if self.write_budget.is_some() {
            let freed = grow_full(&mut self.post_state_checks, &mut self.room.check_slots);
            self.give_back(freed);
        }
        self.post_state_checks.push(key.to_vec());
    }

    /// The node keys the check before the commit has to look at, taken by it,
    /// in key order and each once: those recorded by
    /// [`Self::note_post_state_check`]. Once the rules in force where it
    /// writes changed since the last taking, every node row this attempt
    /// leaves joins them, since a rule the writer did not know of recorded
    /// nothing, and what the check before settled ([`Self::settle_rule`]) is
    /// dropped. The keys joined are paid for as one set until the next taking
    /// or the transaction's end; the caller drops them before either.
    ///
    /// # Errors
    ///
    /// The budget's refusal of those keys, or its stop while they are put in
    /// order: nothing was taken.
    pub fn take_post_state_checks(
        &mut self,
    ) -> Result<Vec<Vec<u8>>, coordinode_core::budget::BudgetStop> {
        // Read before anything is judged: rules changing meanwhile are met at
        // the admission.
        let rules = self.engine.pending_commits().judging_rules();
        if self.is_outdated() {
            // Freed before their charge is, and that before the next one.
            self.settled_rules = Vec::new();
            self.judging_charge = None;
            self.note_written_node_rows()?;
        }
        // Stopped below, the keys joined stay recorded with their charge, and
        // the next taking finds them there.
        self.judged_under = rules;
        order_each_once(&mut self.post_state_checks, self.write_budget.as_deref())?;
        self.room.check_slots = 0;
        Ok(std::mem::take(&mut self.post_state_checks))
    }

    /// Whether the rules in force where this attempt writes changed since it
    /// was judged.
    fn is_outdated(&self) -> bool {
        self.engine
            .pending_commits()
            .is_outdated(&crate::engine::pending::Judged {
                under: self.judged_under,
                changed: &|versions| self.rules_changed_where_written(versions),
            })
    }

    /// Whether `versions` has the rules of a label this attempt writes nodes
    /// under changed since it was judged. Every writer of a node reads the
    /// schema of each label the node carries, implied ones included, or binds
    /// the label's name itself: those labels alone are asked for.
    fn rules_changed_where_written(&self, versions: &crate::engine::pending::RuleVersions) -> bool {
        use coordinode_core::schema::definition::LABEL_CURRENT_REVISION_KEY_PREFIX as BINDING;
        self.schema_reads
            .claims()
            .iter()
            .any(|read| versions.changed_since(&read.scope, self.judged_under))
            || self
                .write_buffer
                .range((Partition::Schema, BINDING.to_vec())..)
                .map_while(|((part, key), _)| {
                    key.strip_prefix(BINDING)
                        .filter(|_| *part == Partition::Schema)
                })
                // A name that is no text binds no label a node can carry.
                .filter_map(|name| core::str::from_utf8(name).ok())
                .any(|name| {
                    versions.changed_since(&self.label_schema_scope(name), self.judged_under)
                })
    }

    /// The key of every node row this attempt leaves: a node's record or a
    /// version of a temporal one; the timeline's own records are none. A key
    /// changed by several deltas comes once for each.
    fn written_node_rows(&self) -> impl Iterator<Item = &[u8]> {
        [Partition::Node, Partition::NodeHistory]
            .into_iter()
            .flat_map(move |part| {
                self.write_buffer
                    .range((part, Vec::new())..)
                    .take_while(move |((p, _), _)| *p == part)
                    .filter(move |((_, key), value)| {
                        value.is_some() && Partition::of_node_row(key) == part
                    })
                    .map(|((_, key), _)| key.as_slice())
            })
            .chain(self.merge_node_deltas.iter().map(|(key, _)| key))
    }

    /// Add every node row this attempt leaves to the keys recorded for the
    /// check before the commit, paid for before they are copied.
    fn note_written_node_rows(&mut self) -> Result<(), coordinode_core::budget::BudgetStop> {
        let (rows, bytes) = self
            .written_node_rows()
            .fold((0, 0), |(rows, bytes), key| (rows + 1, bytes + key.len()));
        // Without places left for them the vector becomes a new one, beside the
        // one its keys are moved from until they are.
        let count = self.post_state_checks.len() + rows;
        let moves = count > self.post_state_checks.capacity();
        let slots = if moves {
            count * core::mem::size_of::<Vec<u8>>()
        } else {
            0
        };
        self.charge_judging(slots + bytes)?;
        let mut keys = std::mem::take(&mut self.post_state_checks);
        if moves {
            keys.reserve_exact(rows);
            // The places the keys were moved from are free.
            let freed = std::mem::take(&mut self.room.check_slots);
            self.give_back(freed * core::mem::size_of::<Vec<u8>>());
        }
        keys.extend(self.written_node_rows().map(<[u8]>::to_vec));
        self.post_state_checks = keys;
        Ok(())
    }

    /// Reserve `bytes` the judging of this attempt is about to hold, given
    /// back when it is judged again or ends.
    fn charge_judging(&mut self, bytes: usize) -> Result<(), coordinode_core::budget::BudgetStop> {
        // The size of memory about to exist fits in u64.
        let bytes = bytes as u64;
        match (&mut self.judging_charge, &self.write_budget) {
            (Some(charge), _) => charge.grow(bytes),
            (None, Some(budget)) => {
                self.judging_charge = Some(budget.hold_for_query(bytes)?);
                Ok(())
            }
            (None, None) => Ok(()),
        }
    }

    /// Settle with this commit a rule other writers are judged by: its record
    /// is written in the same unit as the writes that settle it, while it is
    /// still absent and what it rests on still stands as read. Of several
    /// commits settling one rule each waits for the one ahead and is judged
    /// again by what that one left. A judging that starts over drops what the
    /// one before it settled.
    ///
    /// # Errors
    ///
    /// The budget's refusal: the rule is not settled, and the attempt must
    /// not commit.
    pub fn settle_rule(
        &mut self,
        rule: SettledRule,
    ) -> Result<(), coordinode_core::budget::BudgetStop> {
        if self
            .settled_rules
            .iter()
            .any(|settled| settled.record == rule.record)
        {
            return Ok(());
        }
        // Its keys are named twice more at the admission, and a vector that
        // doubles takes twice its slots.
        let keys = rule.record.1.len()
            + rule
                .rests_on
                .iter()
                .map(|(_, key, _)| key.len())
                .sum::<usize>()
            + (1 + rule.rests_on.len()) * core::mem::size_of::<crate::engine::pending::TreeKey>();
        self.charge_judging(2 * core::mem::size_of::<SettledRule>() + rule.value.len() + 3 * keys)?;
        self.settled_rules.push(rule);
        Ok(())
    }

    /// Record the labels node `key` (a version's included) stored before
    /// this attempt, for the change feed: what routes the node's removal,
    /// document delta or relabelling to subscribers of the labels it had. The
    /// first record of a key stands, so a node changed twice keeps the labels
    /// it had before the first change.
    ///
    /// `stored` is what the writer read of the record through this
    /// transaction. While the attempt has staged no change to the key, that
    /// read came from the snapshot, which its write set makes the record the
    /// commit replaces. Once it has, the read saw the attempt's own write, so
    /// the record is read at the snapshot instead, as it is for a writer with
    /// no labels at hand (a delete by key). A record that did not exist
    /// stored no labels.
    ///
    /// # Errors
    ///
    /// A storage failure reading the record, or a record that does not
    /// decode. A record the budget refuses fails the statement and the
    /// commit instead.
    pub fn note_node_basis(
        &mut self,
        key: &[u8],
        stored: Option<&[coordinode_core::schema::label_id::LabelId]>,
    ) -> StorageResult<()> {
        if self.effects.nodes.contains_key(key) {
            return Ok(());
        }
        let bases = self.effects.nodes.len();
        let growth = self.room.node_bases.growth::<Vec<u8>, LabelIds>(bases);
        if self.admit_staged(growth + key.len()).is_err() {
            return Ok(());
        }
        let row = (Partition::of_node_row(key), key.to_vec());
        let labels = match stored {
            Some(labels) if !self.write_buffer.contains_key(&row) => {
                let paid = self.admit_staged(size_of_val(labels));
                Ok(paid.is_ok().then(|| labels.to_vec()))
            }
            _ => self.labels_before(key),
        };
        let labels = match labels {
            Ok(Some(labels)) => labels,
            none => {
                self.give_back(growth + key.len());
                return none.map(|_| ());
            }
        };
        self.effects.nodes.insert(row.1, labels);
        self.room.node_bases.add(growth);
        Ok(())
    }

    /// The labels node `key` had before this attempt, as recorded for the
    /// change feed; `None` before any writer bound them.
    pub fn node_basis(&self, key: &[u8]) -> Option<&[coordinode_core::schema::label_id::LabelId]> {
        self.effects.nodes.get(key).map(Vec::as_slice)
    }

    /// Record that this attempt removes the relationship whose edge property
    /// key is `key` (a version's or discriminator's included) where no
    /// forward adjacency removal of the attempt names it: a whole adjacency
    /// list removed with its node.
    pub fn note_removed_edge(&mut self, key: &[u8]) {
        if self.effects.removed_edges.contains(key) {
            return;
        }
        let removed = self.effects.removed_edges.len();
        let growth = self.room.removed_edges.growth::<Vec<u8>, ()>(removed);
        if self.admit_staged(growth + key.len()).is_err() {
            return;
        }
        self.effects.removed_edges.insert(key.to_vec());
        self.room.removed_edges.add(growth);
    }

    /// Record what type label `label` implies, transitively (`implies`, its
    /// own label left out), as the writer routing a node of it read the
    /// catalog: the interpretation the change feed routes the attempt's node
    /// effects by after the catalog changes. Every type whose nodes the
    /// attempt changes is recorded, one implying nothing included: the
    /// change feed refuses a node change of a type it has no record for. The
    /// first record of a type
    /// stands: a change of what it implies excludes the writers of the type,
    /// so one attempt reads one.
    pub fn note_implication(
        &mut self,
        label: coordinode_core::schema::label_id::LabelId,
        implies: &[coordinode_core::schema::label_id::LabelId],
    ) {
        if self.implication_noted(label) {
            return;
        }
        let held = size_of_val(implies);
        let growth = self
            .room
            .implications
            .growth::<coordinode_core::schema::label_id::LabelId, LabelIds>(
                self.effects.implications.len(),
            );
        if self.admit_staged(growth + held).is_err() {
            return;
        }
        let mut implies = implies.to_vec();
        implies.sort_unstable();
        implies.dedup();
        self.effects.implications.insert(label, implies);
        self.room.implications.add(growth);
    }

    /// Whether what `label` implies is recorded already: a writer need not
    /// work it out again.
    pub fn implication_noted(&self, label: coordinode_core::schema::label_id::LabelId) -> bool {
        self.effects.implications.contains_key(&label)
    }

    /// Record that this attempt drops label `label`: its identity ends,
    /// which the change feed delivers to the label's readers whether or not
    /// a node of it was left to remove.
    pub fn note_label_dropped(&mut self, label: coordinode_core::schema::label_id::LabelId) {
        self.effects.dropped.insert(label);
    }

    /// Record that this attempt puts `change` in force: what a type implies
    /// changes for every node of it, which the change feed delivers as one
    /// scope change.
    pub fn note_scope_change(&mut self, change: coordinode_core::txn::proposal::ScopeChange) {
        self.effects.scope_changes.push(change);
    }

    /// The labels node `key` stored at this transaction's snapshot, none for
    /// a record that did not exist. Paid for as staged before they are made;
    /// `None` when the budget refuses them.
    fn labels_before(&mut self, key: &[u8]) -> StorageResult<Option<LabelIds>> {
        use coordinode_core::graph::node::NodeRecord;
        let (engine, snapshot) = (self.engine, self.snapshot);
        let part = Partition::of_node_row(key);
        let mut decode = |bytes: Option<&[u8]>| {
            let undecodable = |e| StorageError::Serialization(format!("node record labels: {e}"));
            // A copy of a temporal node's state is no node record.
            let record = bytes.filter(|b| !coordinode_core::graph::node_history::is_node_copy(b));
            let Some(record) = record else {
                return Ok(Some(Vec::new()));
            };
            let len = NodeRecord::labels_len_from_msgpack(record).map_err(undecodable)?;
            let bytes = len * size_of::<coordinode_core::schema::label_id::LabelId>();
            if self.admit_staged(bytes).is_err() {
                return Ok(None);
            }
            let labels = NodeRecord::labels_from_msgpack(record).map_err(undecodable)?;
            Ok(Some(labels))
        };
        match snapshot {
            Some(snap) => engine.with_snapshot_value(&snap, part, key, decode)?,
            None => decode(engine.get(part, key)?.as_deref()),
        }
    }

    /// Read without OCC tracking: write buffer (read-your-own-writes) →
    /// snapshot → legacy engine read. For callers above that perform a
    /// modality-internal read which must NOT participate in conflict detection
    /// (e.g. read-modify-write materialisation of a merge delta).
    pub fn read_untracked(&self, part: Partition, key: &[u8]) -> StorageResult<Option<Vec<u8>>> {
        // One copy, straight from where the value is held into the result.
        self.read_with(part, key, |v| v.map(<[u8]>::to_vec))
    }

    /// [`Self::multi_read_records_each`] for a reader that takes no revisions.
    ///
    /// # Errors
    ///
    /// As [`Self::multi_read_records_each`].
    pub fn multi_read_untracked_each<
        E: From<StorageError> + From<coordinode_core::budget::BudgetStop>,
    >(
        &self,
        part: Partition,
        keys: &[&[u8]],
        budget: Option<&coordinode_core::budget::QueryBudget>,
        mut each: impl FnMut(usize, Option<&[u8]>) -> Result<(), E>,
    ) -> Result<(), E> {
        self.multi_read_records_each(part, keys, budget, |slot, record: Option<(&[u8], ())>| {
            each(slot, record.map(|(value, ())| value))
        })
    }

    /// Batch counterpart of [`Self::read_untracked`], not tracked either: each
    /// key's value is handed to `each` where it is held, never copied: `each`
    /// gets the key's index and its value or `None`, once per key, in the
    /// order of `keys`. A key this transaction wrote is answered from its write buffer (a
    /// delete there is `None`), the others with one batched read through the
    /// transaction's snapshot, or the latest state without one. A reader
    /// holding to a memory budget charges a value before it copies or decodes
    /// it; under `budget`, what this read keeps aside for the keys is charged
    /// before it exists, as in [`StorageEngine::multi_get_each`]. Beside a
    /// value comes what `S` keeps of its revision, as in
    /// [`Self::read_record_with`].
    ///
    /// # Errors
    ///
    /// A storage failure, the budget's refusal, or what `each` returns.
    pub fn multi_read_records_each<
        S: KeepRevision,
        E: From<StorageError> + From<coordinode_core::budget::BudgetStop>,
    >(
        &self,
        part: Partition,
        keys: &[&[u8]],
        budget: Option<&coordinode_core::budget::QueryBudget>,
        mut each: impl FnMut(usize, Option<(&[u8], S)>) -> Result<(), E>,
    ) -> Result<(), E> {
        // Nothing to tell the keys apart by: they are read as they are given.
        if self.write_buffer.is_empty() && !keys.is_empty() {
            return self.stored_multi_get_each(part, keys, budget, each);
        }
        let _lists = crate::engine::core::reserve_slots(
            budget,
            keys.len(),
            core::mem::size_of::<usize>() + core::mem::size_of::<&[u8]>(),
        )?;
        // Room for exactly the keys.
        let mut miss_idx: Vec<usize> = Vec::with_capacity(keys.len());
        let mut miss_keys: Vec<&[u8]> = Vec::with_capacity(keys.len());

        for (i, key) in keys.iter().enumerate() {
            if written_at(&self.write_buffer, part, key).is_some() {
                continue;
            }
            miss_idx.push(i);
            miss_keys.push(key);
        }

        // The read charges all it takes before it hands its first value over,
        // so nothing `each` holds can crowd it out; the own writes standing
        // before a stored key are handed over with it.
        let mut next = 0;
        if !miss_keys.is_empty() {
            self.stored_multi_get_each(part, &miss_keys, budget, |n, record| {
                let slot = miss_idx[n];
                self.own_writes_of(part, keys, next..slot, &mut each)?;
                next = slot + 1;
                each(slot, record)
            })?;
        }

        self.own_writes_of(part, keys, next..keys.len(), &mut each)
    }

    /// One batched read of what is stored under `keys`, through the
    /// transaction's snapshot or of the latest state without one.
    fn stored_multi_get_each<
        S: KeepRevision,
        E: From<StorageError> + From<coordinode_core::budget::BudgetStop>,
    >(
        &self,
        part: Partition,
        keys: &[&[u8]],
        budget: Option<&coordinode_core::budget::QueryBudget>,
        mut each: impl FnMut(usize, Option<(&[u8], S)>) -> Result<(), E>,
    ) -> Result<(), E> {
        let read = |slot: usize, value: Option<crate::engine::core::StoredValue<'_>>| {
            let record = value.map(|value| {
                let revision = S::keep(|| self.told_revision(value.revision()));
                (value.as_bytes(), revision)
            });
            each(slot, record)
        };
        match self.snapshot {
            Some(snap) => self
                .engine
                .snapshot_multi_get_each(&snap, part, keys, budget, read),
            None => self.engine.multi_get_each(part, keys, budget, read),
        }
    }

    /// Hand the buffered writes of `keys[at]` in `part`, each of which has
    /// one, to `each` in their order.
    fn own_writes_of<S: KeepRevision, E>(
        &self,
        part: Partition,
        keys: &[&[u8]],
        at: core::ops::Range<usize>,
        each: &mut impl FnMut(usize, Option<(&[u8], S)>) -> Result<(), E>,
    ) -> Result<(), E> {
        for slot in at {
            if let Some(buffered) = written_at(&self.write_buffer, part, keys[slot]) {
                let unknown = S::keep(|| crate::engine::UNKNOWN_REVISION);
                each(slot, buffered.as_deref().map(|value| (value, unknown)))?;
            }
        }
        Ok(())
    }

    /// Untracked prefix scan over a partition: snapshot-aware (reads through
    /// the MVCC snapshot when set, else latest), no write-buffer overlay and no
    /// OCC tracking. For modality stores that walk a key prefix (temporal
    /// version walks, shard scans) without joining the conflict set.
    pub fn base_prefix_scan(&self, part: Partition, prefix: &[u8]) -> StorageResult<Vec<KvPair>> {
        match self.snapshot {
            Some(snap) => Ok(self
                .engine
                .snapshot_prefix_scan(&snap, part, prefix)?
                .into_iter()
                .map(|(k, v)| (k, v.to_vec()))
                .collect()),
            None => {
                let iter = self.engine.prefix_scan(part, prefix)?;
                let mut results: Vec<KvPair> = Vec::new();
                for guard in iter {
                    let (k, v) = guard.into_inner()?;
                    results.push((k.to_vec(), v.to_vec()));
                }
                Ok(results)
            }
        }
    }

    /// Streaming untracked prefix scan over a partition at the latest committed
    /// state (no snapshot pinning, no buffer overlay, no OCC tracking). Returns
    /// the engine's lazy guard iterator for constant-memory walks of very large
    /// prefixes (shard scans over millions of rows).
    pub fn base_prefix_iter(
        &self,
        part: Partition,
        prefix: &[u8],
    ) -> StorageResult<crate::engine::StorageIter> {
        self.engine.prefix_scan(part, prefix)
    }

    /// Snapshot-isolated seekable range scan over `[start, end]` (inclusive).
    /// The returned iterator can `seek_to` an arbitrary key mid-walk, so one
    /// open iterator skips the dead bytes between disjoint subranges without
    /// reopening per-SST readers per jump (e.g. spatial Z-curve dead-zone
    /// skipping). Reads the transaction's pinned snapshot when present, else the
    /// latest committed seqno. Untracked (no OCC read-set, no buffer overlay) —
    /// for committed-snapshot index scans, like [`Self::base_prefix_scan`].
    #[cfg_attr(feature = "stage-timing", track_caller)]
    pub fn base_range_seekable(
        &self,
        part: Partition,
        start: &[u8],
        end: &[u8],
    ) -> StorageResult<crate::engine::SeekableStorageIter> {
        let seqno = self.snapshot.unwrap_or_else(|| self.engine.view_snapshot());
        self.engine.range_seekable(part, start, end, seqno)
    }

    /// Point read at an explicit snapshot seqno (not the transaction's own read
    /// snapshot), untracked. For visibility probes that pin a caller-supplied
    /// point-in-time (e.g. the MVCC reachability filter).
    pub fn snapshot_get_at(
        &self,
        snapshot: StorageSnapshot,
        part: Partition,
        key: &[u8],
    ) -> StorageResult<Option<Vec<u8>>> {
        Ok(self
            .engine
            .snapshot_get_unchecked(&snapshot, part, key)?
            .map(|b| b.to_vec()))
    }

    /// Read-your-own-writes probe into the write buffer (no storage read, no
    /// OCC tracking). `Some(&Some(v))` = buffered put, `Some(&None)` =
    /// buffered tombstone, `None` = not buffered.
    pub fn buffered(&self, part: Partition, key: &[u8]) -> Option<&Option<Vec<u8>>> {
        written_at(&self.write_buffer, part, key)
    }

    /// Borrow the buffered writes (for the commit path's read-only scan +
    /// CDC pre-image collection).
    pub fn write_buffer(&self) -> &WriteBuffer {
        &self.write_buffer
    }

    /// The buffered writes of `part` whose keys start with `prefix`, in key
    /// order: a range of the buffer, however many other writes it holds.
    fn buffered_with_prefix<'s>(
        &'s self,
        part: Partition,
        prefix: &'s [u8],
    ) -> impl Iterator<Item = (&'s [u8], Option<&'s [u8]>)> + 's {
        written_from(&self.write_buffer, part, prefix)
            .take_while(move |((p, k), _)| *p == part && k.starts_with(prefix))
            .map(|((_, k), v)| (k.as_slice(), v.as_deref()))
    }

    /// The buffered writes of `part` whose keys lie in `[start, end)`, in key
    /// order: a range of the buffer.
    fn buffered_in_range<'s>(
        &'s self,
        part: Partition,
        start: &'s [u8],
        end: &'s [u8],
    ) -> impl Iterator<Item = (&'s [u8], Option<&'s [u8]>)> + 's {
        written_from(&self.write_buffer, part, start)
            .take_while(move |((p, k), _)| *p == part && k.as_slice() < end)
            .map(|((_, k), v)| (k.as_slice(), v.as_deref()))
    }

    /// Whether the write buffer holds no buffered mutations (commit read-only
    /// fast exit).
    pub fn write_buffer_is_empty(&self) -> bool {
        self.write_buffer.is_empty()
    }

    /// The OCC read-set accumulated so far, for commit-time conflict
    /// validation. `None` until the first tracked read (and in legacy mode).
    pub fn occ_scope(&self) -> Option<&OccScope> {
        self.occ_scope.as_ref()
    }

    /// Repin the read timestamp. Transitional: the executor reassigns its read
    /// ts at statement start (e.g. after resolving a causal-read watermark) and
    /// syncs it here so the transaction's snapshot reads agree.
    pub fn set_read_ts(&mut self, read_ts: Timestamp) {
        self.read_ts = read_ts;
    }

    /// Set (or clear) the MVCC read snapshot. Transitional: the executor opens
    /// the snapshot after building the context and syncs it here. The pin
    /// follows the snapshot: history at the new seqno is protected for the
    /// rest of the transaction, the old pin is released.
    ///
    /// Setting the snapshot it already holds keeps the pin it has: the executor
    /// syncs before every read, and re-pinning the same seqno each time would
    /// take the watermark lock per read for nothing.
    pub fn set_snapshot(&mut self, snapshot: Option<StorageSnapshot>) {
        if snapshot.is_some() && snapshot == self.snapshot && self.snapshot_pin.is_some() {
            return;
        }
        self.snapshot = snapshot;
        self.snapshot_pin = snapshot.and_then(|s| self.engine.pin_snapshot_at(s));
        self.validate_from = snapshot.map(|s| Self::first_unseen(self.engine, s));
    }

    /// Take a snapshot whose pin the caller already holds, from
    /// [`Deployment::pin_new_snapshot`](crate::engine::core::Deployment::pin_new_snapshot),
    /// rather than pinning it here after
    /// the fact.
    pub fn adopt_snapshot(&mut self, snapshot: StorageSnapshot, pin: Option<SnapshotPin>) {
        self.snapshot = Some(snapshot);
        self.snapshot_pin = pin;
        self.validate_from = Some(Self::first_unseen(self.engine, snapshot));
    }

    /// The adjacency time-travel snapshot, if any. Adjacency base reads go
    /// through this so post-snapshot merge operands stay invisible.
    pub fn adj_snapshot(&self) -> Option<StorageSnapshot> {
        self.adj_snapshot
    }

    /// Set (or clear) the adjacency time-travel snapshot. Taken at statement
    /// start or overridden by `AS OF TIMESTAMP`.
    pub fn set_adj_snapshot(&mut self, snapshot: Option<StorageSnapshot>) {
        self.adj_snapshot = snapshot;
    }

    /// Set (or clear) the timestamp oracle. Transitional: some callers flip a
    /// context from legacy into MVCC mode after construction (tests, and the
    /// executor before a write statement); syncing the oracle keeps the
    /// buffer-vs-engine decision and OCC-scope creation in agreement. `None`
    /// is legacy mode.
    pub fn set_oracle(&mut self, oracle: Option<&'a TimestampOracle>) {
        self.oracle = oracle;
    }

    /// Buffer an adjacency add, after everything staged before it. Not
    /// OCC-tracked.
    pub fn merge_adj_add(&mut self, adj_key: &[u8], uid: u64) {
        self.stage_adj_op(adj_key, AdjOp::Add(uid));
    }

    /// Buffer an adjacency remove, after everything staged before it. Not
    /// OCC-tracked.
    pub fn merge_adj_remove(&mut self, adj_key: &[u8], uid: u64) {
        self.stage_adj_op(adj_key, AdjOp::Remove(uid));
    }

    /// Decide every stated condition against authoritative state and this
    /// attempt's own staged writes.
    ///
    /// A condition the evaluator cannot decide refuses the commit rather than
    /// passing it: an undecidable claim is not a satisfied one, and admitting
    /// it would mean the protection is absent exactly where the evidence is.
    ///
    /// The claims [`decided_before_admission`] are left to
    /// [`Self::decide_uncovered_uniques`].
    fn evaluate_claims(&self, kept_counts: &CountChanges) -> Result<(), CommitError> {
        use crate::engine::claims::evaluate::{Evaluation, Verdict};

        #[cfg(any(test, feature = "test-faults"))]
        self.engine.catalog_trace.claimed(self.claims.claims());
        if self.claims.claims().iter().all(decided_before_admission) {
            return Ok(());
        }
        // The attempt's view as a sequence number, which is what "written
        // since" is asked in. The pinned snapshot is that number by
        // construction; `read_ts` only coincides with it where the oracle and
        // the engine share one space, and reading it here would make the
        // check silently pass wherever they do not. A transaction without a
        // snapshot is the legacy direct path, which has no view to protect and
        // applies as it goes.
        let view = self.snapshot.unwrap_or_else(|| self.engine.view_snapshot());
        // What the attempt could not have seen starts below its snapshot when
        // commits were still in flight under it, as for the write set: those
        // land beneath the snapshot after the reads were made.
        let unseen_from = self.validate_from.unwrap_or(view);
        let evaluation =
            Evaluation::new(self.engine, &self.merge_adj_ops, &self.write_buffer, view)
                .with_unseen_from(unseen_from)
                .with_node_deltas(&self.merge_node_deltas)
                .with_kept_counts(kept_counts)
                .with_claims(&self.claims)
                .with_budget(self.write_budget.as_deref());
        for claim in self
            .claims
            .claims()
            .iter()
            .filter(|claim| !decided_before_admission(claim))
        {
            let verdict = evaluation.decide(claim)?;
            match verdict {
                Verdict::Holds => {}
                Verdict::Broken => {
                    use coordinode_core::txn::invariant::{ClaimPredicate, ClaimScope};
                    return Err(match (&claim.scope, &claim.predicate) {
                        (
                            ClaimScope::EdgeTypeSchema { edge_type, .. },
                            ClaimPredicate::WrittenUnderDefinition,
                        ) => CommitError::DefinitionChanged {
                            edge_type: edge_type.clone(),
                        },
                        (scope, predicate) => CommitError::InvariantRefused {
                            reason: format!("{predicate:?} no longer holds on {scope:?}"),
                        },
                    });
                }
                Verdict::Undecidable => {
                    return Err(CommitError::InvariantRefused {
                        reason: format!(
                            "{:?} on {:?} cannot be decided here, so it cannot be admitted",
                            claim.predicate, claim.scope
                        ),
                    });
                }
                Verdict::Violates(violation) => {
                    let label = match &claim.scope {
                        coordinode_core::txn::invariant::ClaimScope::LabelSchema {
                            label, ..
                        } => label.clone(),
                        other => format!("{other:?}"),
                    };
                    return Err(CommitError::CandidateViolation {
                        label,
                        node: violation.node,
                        reason: violation.reason,
                    });
                }
                Verdict::Contradicts(reason) => {
                    return Err(match &claim.scope {
                        coordinode_core::txn::invariant::ClaimScope::EdgeTypeSchema {
                            edge_type,
                            ..
                        } => CommitError::DefinitionContradicted {
                            edge_type: edge_type.clone(),
                            reason,
                        },
                        coordinode_core::txn::invariant::ClaimScope::LabelSchema {
                            label, ..
                        } => CommitError::ImplicationContradicted {
                            label: label.clone(),
                            reason,
                        },
                        scope => CommitError::InvariantRefused {
                            reason: format!("{:?} on {scope:?}: {reason}", claim.predicate),
                        },
                    });
                }
                Verdict::HeldBy { holder, values } => {
                    return Err(match &claim.scope {
                        coordinode_core::txn::invariant::ClaimScope::UniqueValue {
                            generation,
                            ..
                        } => CommitError::UniqueValueHeld {
                            generation: *generation,
                            values,
                            holder,
                        },
                        scope => CommitError::InvariantRefused {
                            reason: format!(
                                "{:?} on {scope:?} is held by node {}",
                                claim.predicate,
                                holder.as_raw()
                            ),
                        },
                    });
                }
                Verdict::OverLimit { limit } => {
                    return Err(match &claim.scope {
                        coordinode_core::txn::invariant::ClaimScope::UniqueValue {
                            generation,
                            ..
                        } => CommitError::UniquenessUnresolved {
                            generation: *generation,
                            limit,
                        },
                        scope => CommitError::InvariantRefused {
                            reason: format!(
                                "{:?} on {scope:?} would read more than {limit} rows to decide",
                                claim.predicate
                            ),
                        },
                    });
                }
            }
        }
        Ok(())
    }

    /// The first claim of a unique value this attempt takes that another owner
    /// contests, and that owner: one holding the value, by its entry as it
    /// stands committed now, at an instant this attempt's own owner does as
    /// the attempt leaves it. An owner `counts` turns down is passed over.
    /// `None` when no contest is shown, as once the attempt's writes were
    /// handed over: what it held then is not known here any more. What is
    /// read is paid from `budget`.
    ///
    /// # Errors
    ///
    /// A storage failure, or the refusal of the budget.
    pub fn contested_unique(
        &self,
        budget: &coordinode_core::budget::QueryBudget,
        mut counts: impl FnMut(&Claim, coordinode_core::index::derive::EntryOwner) -> bool,
    ) -> StorageResult<Option<(&Claim, coordinode_core::index::derive::EntryOwner)>> {
        use crate::engine::claims::evaluate::{Staged, contesting_owner};
        use coordinode_core::txn::invariant::{ClaimPredicate, ClaimScope};
        for claim in self.claims.claims() {
            let (
                ClaimScope::UniqueValue { generation, tuple },
                ClaimPredicate::UniqueHolder { node, timeline, .. },
            ) = (&claim.scope, &claim.predicate)
            else {
                continue;
            };
            let owner = contesting_owner(
                self.engine,
                (*generation, tuple),
                (*node, timeline.as_ref()),
                Staged {
                    points: &self.write_buffer,
                    deltas: Some(&self.merge_node_deltas),
                },
                budget,
                |owner| counts(claim, owner),
            )?;
            if let Some(owner) = owner {
                return Ok(Some((claim, owner)));
            }
        }
        Ok(None)
    }

    /// Decide the unique values this attempt takes in indexes still being
    /// built, one read of the uncovered nodes per index generation for all
    /// of its values together, so the read limit bounds what the commit
    /// reads rather than what each value does.
    fn decide_uncovered_uniques(&self) -> Result<(), CommitError> {
        use crate::engine::claims::evaluate::{
            Staged, Verdict, uncovered_holders, wanted_by_generation,
        };

        let unlimited;
        let budget = match self.write_budget.as_deref() {
            Some(budget) => budget,
            None => {
                unlimited = coordinode_core::budget::QueryBudget::new(u64::MAX);
                &unlimited
            }
        };
        let mut held = budget.empty_charge();
        let groups =
            wanted_by_generation(self.claims.claims(), &mut held).map_err(CommitError::Budget)?;
        let staged = Staged {
            points: &self.write_buffer,
            deltas: Some(&self.merge_node_deltas),
        };
        for (generation, (source, timeline, wanted)) in groups {
            let known = (source, timeline.as_ref());
            match uncovered_holders(self.engine, wanted, known, staged, budget)? {
                Verdict::HeldBy { holder, values } => {
                    return Err(CommitError::UniqueValueHeld {
                        generation,
                        values,
                        holder,
                    });
                }
                Verdict::OverLimit { limit } => {
                    return Err(CommitError::UniquenessUnresolved { generation, limit });
                }
                Verdict::Holds => {}
                // Not a verdict this read gives; not a pass either.
                other @ (Verdict::Broken
                | Verdict::Undecidable
                | Verdict::Violates(_)
                | Verdict::Contradicts(_)) => {
                    return Err(CommitError::InvariantRefused {
                        reason: format!("unique values of {generation} decided {other:?}"),
                    });
                }
            }
        }
        Ok(())
    }

    /// State a condition this attempt's result depends on.
    ///
    /// Called by the writer that knows the condition, as it writes: the
    /// storage layer sees keys and operands and cannot recover from them
    /// which graph predicate a mutation was constructed against.
    /// Whether it was added: a condition already stated is held once.
    pub fn claim(&mut self, claim: Claim) -> bool {
        self.claims.insert(claim)
    }

    /// Make room for `more` claims, the bytes the set grows by charged as a
    /// staged write is, before it grows: claims stated after this up to
    /// `more` grow nothing. What each claim owns is the caller's to charge.
    ///
    /// # Errors
    ///
    /// The budget's refusal, after which every later write is refused too.
    pub fn reserve_claims(
        &mut self,
        more: usize,
    ) -> Result<(), coordinode_core::budget::BudgetStop> {
        self.admit_staged(self.claims.room_for(more))?;
        self.claims.reserve(more);
        Ok(())
    }

    /// Record that this attempt read `label`'s schema at `revision` (`0` when
    /// the label has none). If the attempt writes, its commit depends on that
    /// schema still being the one in force; if it only reads, on nothing.
    /// Without room for it in the statement's budget the commit is refused.
    pub fn note_label_schema_read(&mut self, label: &str, revision: u64) {
        self.note_schema_claim(
            label,
            coordinode_core::txn::invariant::ClaimPredicate::SchemaRead { revision },
        );
    }

    /// Hold the claim `predicate` on `label`'s schema, once: charged as a
    /// staged write is before the name is copied into it, and a refusal of
    /// that refuses the commit, which would not know what it depends on.
    fn note_schema_claim(
        &mut self,
        label: &str,
        predicate: coordinode_core::txn::invariant::ClaimPredicate,
    ) {
        let generation = self.schema_generation;
        let namespace = self.engine.namespace();
        let held = self
            .schema_reads
            .holds_label_schema(namespace, label, &predicate, generation);
        if held {
            return;
        }
        let more = self.schema_reads.more_to_fit_one();
        let room = self.schema_reads.room_for(more.max(1));
        if self.admit_staged(room + label.len()).is_err() {
            return;
        }
        self.schema_reads.reserve(more);
        let scope = self.label_schema_scope(label);
        self.schema_reads
            .insert(Claim::new(scope, predicate, generation));
    }

    /// Record that the schema of `label` this attempt read at `revision`
    /// carries a candidate being proved. If the attempt writes, every node
    /// it writes under the label must satisfy the candidate too.
    pub fn note_label_candidate_read(&mut self, label: &str, revision: u64) {
        self.note_schema_claim(
            label,
            coordinode_core::txn::invariant::ClaimPredicate::CandidateAdmits { revision },
        );
    }

    /// The claim scope of `label`'s schema in the namespace this attempt
    /// reads and writes.
    #[must_use]
    pub fn label_schema_scope(&self, label: &str) -> coordinode_core::txn::invariant::ClaimScope {
        coordinode_core::txn::invariant::ClaimScope::LabelSchema {
            namespace: self.engine.namespace(),
            label: label.to_string(),
        }
    }

    /// The claim scope of the types directly implying `label` in the
    /// namespace this attempt reads and writes.
    #[must_use]
    pub fn implying_types_scope(
        &self,
        label: coordinode_core::schema::label_id::LabelId,
    ) -> coordinode_core::txn::invariant::ClaimScope {
        coordinode_core::txn::invariant::ClaimScope::ImplyingTypes {
            namespace: self.engine.namespace(),
            label,
        }
    }

    /// The claim scope of the definition of relationship type `edge_type` in
    /// the namespace this attempt reads and writes.
    #[must_use]
    pub fn edge_type_schema_scope(
        &self,
        edge_type: &str,
    ) -> coordinode_core::txn::invariant::ClaimScope {
        coordinode_core::txn::invariant::ClaimScope::EdgeTypeSchema {
            namespace: self.engine.namespace(),
            edge_type: edge_type.to_string(),
        }
    }

    /// The dependence of this attempt's relationships on the definitions they
    /// were written under, one claim for each of the types `written`. Taken
    /// from the staged writes, so every writer of a relationship states it
    /// and no reader does. A definition the attempt publishes itself is the
    /// one its writes are held to.
    /// `budget` pays for the claims before they are made.
    fn written_definitions<'b>(
        &self,
        written: &[TouchedType<'_>],
        budget: Option<&'b coordinode_core::budget::QueryBudget>,
    ) -> Result<WrittenUnder<'b>, coordinode_core::budget::BudgetStop> {
        let names: usize = written.iter().map(|edge_type| edge_type.name.len()).sum();
        let places = written.len() * size_of::<Claim>();
        // The size of memory about to exist fits in u64.
        let paid = budget
            .map(|budget| budget.reserve((places + names) as u64))
            .transpose()?;
        let mut claims = Vec::with_capacity(written.len());
        for TouchedType { name, .. } in written {
            if !self.publishes_definition(name) {
                claims.push(Claim::new(
                    self.edge_type_schema_scope(name),
                    coordinode_core::txn::invariant::ClaimPredicate::WrittenUnderDefinition,
                    self.schema_generation,
                ));
            }
        }
        Ok(WrittenUnder {
            claims,
            places,
            names,
            paid,
        })
    }

    /// State what the staged relationships rest on: the claims of `counts`
    /// and those of `under`. Each is paid for with the names it owns, as long
    /// as this attempt's set holds it; what is returned pays for the copy the
    /// table of attempts in flight takes of them.
    fn state_written<'b>(
        &mut self,
        counts: &crate::engine::cardinality::CommitCounts<'_>,
        under: WrittenUnder<'b>,
        budget: Option<&'b coordinode_core::budget::QueryBudget>,
    ) -> Result<
        Option<coordinode_core::budget::MemoryCharge<'b>>,
        coordinode_core::budget::BudgetStop,
    > {
        let (counted, counted_names) = counts.claims_room();
        let stated = counted + under.claims.len();
        if stated == 0 {
            return Ok(None);
        }
        self.reserve_claims(stated)?;
        self.admit_staged(counted_names)?;
        let copy = ClaimSet::new().room_for(stated) + counted_names + under.names;
        let in_flight = budget
            .map(|budget| budget.reserve(copy as u64))
            .transpose()?;
        for claim in counts.claims(self.schema_generation).chain(under.claims) {
            self.claims.insert(claim);
        }
        if let Some(mut paid) = under.paid {
            // The list is gone, the names are the set's.
            paid.shrink(under.places as u64);
            paid.keep_until_query_ends();
        }
        Ok(in_flight)
    }

    /// Hold the relationships this attempt writes of the types `written` to
    /// the definitions it leaves in force, as all its writes together leave
    /// them: a property set after the relationship was created counts, and
    /// one removed since does not. Every writer of a relationship passes here.
    ///
    /// Returns the stored records the answer rests on, for the commit to
    /// protect. Under a definition published since the attempt's view nothing
    /// is concluded: [`Self::written_definitions`] refuses that attempt.
    fn hold_to_definitions<'b>(
        &self,
        written: &[TouchedType<'_>],
        budget: Option<&'b coordinode_core::budget::QueryBudget>,
    ) -> Result<crate::engine::claims::evaluate::edge_type::RestsOn<'b>, CommitError> {
        use crate::engine::claims::evaluate::{Verdict, edge_type as judge};

        let found = judge::judge_written(
            self.engine,
            written,
            &self.merge_adj_ops,
            &self.write_buffer,
            budget,
        )?;
        for (edge_type, reason) in found.broken {
            let unseen_from = self
                .validate_from
                .or(self.snapshot)
                .unwrap_or_else(|| self.engine.view_snapshot());
            let superseded = !self.publishes_definition(edge_type)
                && judge::unchanged_since(self.engine, edge_type, unseen_from)? == Verdict::Broken;
            if !superseded {
                return Err(CommitError::RelationshipViolation {
                    edge_type: edge_type.to_owned(),
                    reason,
                });
            }
        }
        Ok(found.rests_on)
    }

    /// Protect the stored records `rests_on` names, as [`Self::protect_read`]
    /// does. The keys move with what pays for them, which then also pays for
    /// the table they move into and the copy each has among the guards of the
    /// admission.
    fn protect_records(
        &mut self,
        rests_on: crate::engine::claims::evaluate::edge_type::RestsOn<'_>,
    ) -> Result<(), coordinode_core::budget::BudgetStop> {
        use crate::engine::claims::evaluate::edge_type::RestsOn;

        let count = rests_on.records.len();
        if count == 0 {
            return Ok(());
        }
        let mut paid = rests_on.paid;
        if self.protected_reads.capacity() - self.protected_reads.len() < count {
            if let Some(paid) = &mut paid {
                // Fewer than three slots for each entry, and four at least.
                let slots = 3 * (self.protected_reads.len() + count) + 4;
                paid.grow((slots * size_of::<((Partition, Vec<u8>), StorageSnapshot)>()) as u64)?;
            }
            self.protected_reads.reserve(count);
        }
        let (mut dropped, mut guards) = (0, 0);
        for key in rests_on.records {
            let len = key.len();
            if self.protect_key(Partition::EdgeProp, key) {
                guards += RestsOn::SLOT + len;
            } else {
                dropped += len;
            }
        }
        if let Some(mut paid) = paid {
            paid.shrink((count * RestsOn::SLOT + dropped) as u64);
            paid.grow(guards as u64)?;
            paid.keep_until_query_ends();
        }
        Ok(())
    }

    /// Whether this attempt publishes a definition of `edge_type` itself.
    fn publishes_definition(&self, edge_type: &str) -> bool {
        let pointer =
            coordinode_core::schema::definition::encode_edge_type_current_revision_key(edge_type);
        self.write_buffer
            .contains_key(&(Partition::Schema, pointer))
    }

    /// Replace the trend each bound claim was stated with by the one this
    /// attempt's staged writes show for its scope, so the registry admits it
    /// beside attempts its writes cannot break and that cannot break it.
    /// Taken from the writes, which is all the attempt can change, and again
    /// on every commit attempt, since the writes are the same each time.
    fn state_bound_trends(&mut self) {
        use coordinode_core::txn::invariant::{ClaimPredicate, ClaimScope};

        if !self
            .claims
            .claims()
            .iter()
            .any(|c| matches!(c.predicate, ClaimPredicate::CardinalityBound { .. }))
        {
            return;
        }
        // In place: nothing is copied or allocated to restate the claims.
        let (merge_adj_ops, write_buffer) = (&self.merge_adj_ops, &self.write_buffer);
        self.claims.restate(|scope, predicate| {
            if let (
                ClaimScope::Incident {
                    node,
                    edge_type,
                    direction,
                },
                ClaimPredicate::CardinalityBound { trend, .. },
            ) = (scope, predicate)
            {
                *trend = crate::engine::cardinality::scope_trend(
                    *node,
                    edge_type,
                    *direction,
                    merge_adj_ops,
                    write_buffer,
                );
            }
        });
    }

    /// Whether this attempt stages anything the commit would write.
    fn stages_writes(&self) -> bool {
        !self.write_buffer.is_empty()
            || !self.range_removals.is_empty()
            || !self.stamped.is_empty()
            || !self.merge_adj_ops.is_empty()
            || !self.merge_node_deltas.is_empty()
            || !self.merge_counter_deltas.is_empty()
            || self.stages_table_rows()
    }

    /// Refuse the commit when a record stated with [`Self::expect_version`]
    /// is no longer at the version named, carrying the version that is there,
    /// unless that very engine condition was stated with a rebase
    /// ([`Self::accept_condition_rebasing`]) that rewrites this attempt's
    /// staged value over the one standing there. The commit holds the keys
    /// it writes by now, so what the rebase reads cannot move before the
    /// write applies.
    fn check_expected_versions(&mut self) -> Result<(), CommitError> {
        use crate::engine::UNKNOWN_REVISION;
        let Self {
            engine,
            expected_versions,
            accepted_writes,
            write_buffer,
            derived,
            ..
        } = self;
        for (at, (part, key, expected, of)) in expected_versions.iter_mut().enumerate() {
            let current = engine.record_condition(*part, key)?;
            // A record whose commit is not known has no version to compare
            // a caller's condition with; only the engine's own condition
            // names that state.
            if current == Some(UNKNOWN_REVISION)
                && (*of == ConditionOf::Caller || *expected != Some(UNKNOWN_REVISION))
            {
                return Err(StorageError::RevisionUnavailable {
                    partition: part.name(),
                }
                .into());
            }
            if current == *expected {
                continue;
            }
            // Asked of this condition alone: another condition stated on the
            // same record keeps its own check.
            if let (ConditionOf::Engine, Some(standing_at)) = (*of, current)
                && let Some(rebase) = accepted_writes
                    .iter()
                    .find(|accepted| accepted.condition == at)
                    .and_then(|accepted| accepted.rebase.as_ref())
                && let Some(Some(staged)) = write_buffer.get_mut(&(*part, key.clone()))
                && engine.read_conditioned(*part, key, |found| match found {
                    Some((standing, at)) if at == standing_at => rebase(standing, staged),
                    _ => Ok(false),
                })??
            {
                // Written now over the value standing there, at its condition.
                *expected = current;
                continue;
            }
            // An index definition the effects were bound to moved under
            // them (a build published, a rebuild or a drop): the write lost
            // to that change and runs again under the one in force.
            if *part == Partition::Schema && derived.binds(key) {
                return Err(CommitError::Conflict(
                    "an index this transaction writes changed before it committed".into(),
                ));
            }
            return Err(CommitError::RevisionMismatch {
                expected: *expected,
                current,
            });
        }
        Ok(())
    }

    /// Refuse the commit when a record it depends on
    /// ([`Self::protect_read`]) was written since the view it was read from.
    fn check_protected_reads(&self) -> Result<(), CommitError> {
        for ((part, key), from) in &self.protected_reads {
            if self.engine.written_since_snapshot(*part, key, *from)? {
                return Err(CommitError::Conflict(format!(
                    "read conflict: a record in the {part:?} partition this transaction read \
                     and depends on was written by a transaction that committed after it was \
                     read from start_ts={from}",
                )));
            }
        }
        Ok(())
    }

    /// Commit only while no match of `pattern` is committed past this
    /// attempt's view: it found none, and creates one.
    ///
    /// What it creates shares no key with another match of the pattern, so
    /// the write set cannot tell the two apart. The pattern alone keeps no
    /// other attempt in flight out; a claim on
    /// [`ClaimScope::SoughtMatch`](coordinode_core::txn::invariant::ClaimScope::SoughtMatch)
    /// does.
    ///
    /// # Errors
    ///
    /// The budget's refusal of what the pattern holds, after which every
    /// later write is refused too.
    pub fn depend_on_absence(
        &mut self,
        pattern: SoughtMatch,
    ) -> Result<(), coordinode_core::budget::BudgetStop> {
        // A size of memory that exists fits in usize.
        let held = pattern.held_bytes() as usize;
        self.admit_staged(held)?;
        if let Some(held_bytes) = &mut self.held_bytes {
            *held_bytes += held;
        }
        self.sought_absent.push(pattern);
        Ok(())
    }

    /// Refuse the commit when a match this attempt found absent
    /// ([`Self::depend_on_absence`]) was committed past its view.
    fn check_sought_absent(&self) -> Result<(), CommitError> {
        use crate::engine::claims::evaluate::sought::{UnseenMatch, committed_since};

        if self.sought_absent.is_empty() {
            return Ok(());
        }
        // As for the claims: from the oldest commit that could still land
        // under the view when it was chosen.
        let unseen_from = self
            .validate_from
            .or(self.snapshot)
            .unwrap_or_else(|| self.engine.view_snapshot());
        let found = committed_since(
            self.engine,
            &self.sought_absent,
            unseen_from,
            &self.write_buffer,
            self.write_budget.as_deref(),
        );
        match found {
            Ok(None) => Ok(()),
            Ok(Some(UnseenMatch { node, commit_ts })) => {
                Err(CommitError::SoughtMatchCommitted { node, commit_ts })
            }
            Err(StorageError::Budget(stop)) => Err(CommitError::Budget(stop)),
            Err(error) => Err(error.into()),
        }
    }

    /// Write this record only while its version is still `expected`.
    ///
    /// `None` means the record must not exist: the create-if-absent form,
    /// which is the same condition with nothing on the other side of it.
    ///
    /// The condition is checked at commit against committed state, in the
    /// same protected step as the write set, because a check performed here
    /// would prove something about a moment that has passed. What the caller
    /// gets from stating it is a refusal carrying the version that is there
    /// now, so a retry needs no second read.
    ///
    /// This is the caller's form: a record whose commit is not known has no
    /// version, so any condition on it, absence and zero included, refuses
    /// the commit with [`StorageError::RevisionUnavailable`].
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidConfig`] for a commutative partition.
    pub fn expect_version(
        &mut self,
        part: Partition,
        key: &[u8],
        expected: Option<u64>,
    ) -> StorageResult<()> {
        self.expect(part, key, expected, ConditionOf::Caller)
            .map(|_| ())
    }

    /// The engine's own writers' form of [`Self::expect_version`], naming the
    /// condition [`StorageEngine::record_condition`] read:
    /// [`crate::engine::UNKNOWN_REVISION`] names a live record whose commit
    /// is not known, and the write is admitted only while nothing has written
    /// it, as every write gives it a known version. A known version named of
    /// a record in that state is refused as unanswerable.
    ///
    /// Never for a version a caller supplies: a caller holding no version of
    /// such a record would write past its lost revision by naming zero.
    ///
    /// # Errors
    ///
    /// As [`Self::expect_version`].
    pub fn expect_condition(
        &mut self,
        part: Partition,
        key: &[u8],
        condition: Option<u64>,
    ) -> StorageResult<()> {
        self.expect(part, key, condition, ConditionOf::Engine)
            .map(|_| ())
    }

    /// State the condition; its place among the attempt's conditions, or
    /// `None` when a transaction straight on the engine decided it at once.
    fn expect(
        &mut self,
        part: Partition,
        key: &[u8],
        expected: Option<u64>,
        of: ConditionOf,
    ) -> StorageResult<Option<usize>> {
        use crate::engine::UNKNOWN_REVISION;
        if part.is_commutative() {
            return Err(StorageError::InvalidConfig(format!(
                "the {part:?} partition is merge-composed: its rows are folded from \
                 operands, so a write cannot be conditioned on their version"
            )));
        }
        // Legacy mode applies each write as it is made, so a condition
        // checked at the commit would see this attempt's own writes. It is
        // decided now, before them; one that fails now is kept and refuses
        // the commit as usual.
        if self.oracle.is_none() {
            let current = self.engine.record_condition(part, key)?;
            if current == expected
                && (of == ConditionOf::Engine || current != Some(UNKNOWN_REVISION))
            {
                return Ok(None);
            }
        }
        self.expected_versions
            .push((part, key.to_vec(), expected, of));
        Ok(Some(self.expected_versions.len() - 1))
    }

    /// Build on the record at `key` as written at `version`, a write this
    /// transaction may have made after its snapshot and read past it: its own
    /// write of the record conflicts only with a change past `version`. The
    /// commit is refused unless the record is still at `version`
    /// ([`Self::expect_version`]); the write-set check that would refuse any
    /// write of the record since the snapshot is not made for it. Every other
    /// record keeps that check, and the snapshot the transaction reads does
    /// not move.
    ///
    /// For a write whose content the caller has read and judged one it may
    /// build on (an implicit label binding, which declares nothing), never
    /// for one it has not.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::expect_version`].
    pub fn accept_written_at(
        &mut self,
        part: Partition,
        key: &[u8],
        version: u64,
    ) -> StorageResult<()> {
        self.accept(part, key, version, ConditionOf::Caller, None)
    }

    /// [`Self::accept_written_at`] at the condition
    /// [`StorageEngine::record_condition`] read, in the engine's form
    /// ([`Self::expect_condition`]). Never for a version a caller supplies.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::expect_version`].
    pub fn accept_condition_written_at(
        &mut self,
        part: Partition,
        key: &[u8],
        condition: u64,
    ) -> StorageResult<()> {
        self.accept(part, key, condition, ConditionOf::Engine, None)
    }

    /// [`Self::accept_condition_written_at`] for an engine catalog write
    /// that can stand on one kind of later write of the record: when this
    /// condition no longer holds at the commit, `rebase` is asked, once the
    /// commit holds the key, to rewrite this attempt's staged value over the
    /// value standing there; `false` from it refuses the commit as the moved
    /// condition would. Only this condition is rebased: another condition on
    /// the same record keeps its own check. A transaction straight on the
    /// engine decides the condition at once and rebases nothing.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::expect_version`].
    pub fn accept_condition_rebasing(
        &mut self,
        part: Partition,
        key: &[u8],
        condition: u64,
        rebase: ConditionRebase,
    ) -> StorageResult<()> {
        self.accept(part, key, condition, ConditionOf::Engine, Some(rebase))
    }

    fn accept(
        &mut self,
        part: Partition,
        key: &[u8],
        version: u64,
        of: ConditionOf,
        rebase: Option<ConditionRebase>,
    ) -> StorageResult<()> {
        if let Some(condition) = self.expect(part, key, Some(version), of)? {
            self.accepted_writes.push(Accepted { condition, rebase });
        }
        Ok(())
    }

    /// Bind this transaction's index effects to the definition stored at
    /// `key` as it was at `version`: a transition or drop of the index
    /// before this commit refuses it, so no effect lands under a retired
    /// binding. Conditioned once per definition, however many effects follow.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::expect_version`].
    pub fn bind_index_definition(&mut self, key: &[u8], version: Option<u64>) -> StorageResult<()> {
        self.bind_definition(key, version, ConditionOf::Caller)
    }

    /// [`Self::bind_index_definition`] at the condition the engine read of
    /// the definition, in the engine's form ([`Self::expect_condition`]).
    /// Never for a version a caller supplies.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::expect_version`].
    pub fn bind_index_condition(
        &mut self,
        key: &[u8],
        condition: Option<u64>,
    ) -> StorageResult<()> {
        self.bind_definition(key, condition, ConditionOf::Engine)
    }

    fn bind_definition(
        &mut self,
        key: &[u8],
        version: Option<u64>,
        of: ConditionOf,
    ) -> StorageResult<()> {
        // The engine binds a definition once however many effects follow;
        // a caller's binding is its own condition, stated even when the
        // engine's path bound the definition first, since the engine's
        // condition admits a definition of unknown commit and the caller's
        // refuses it.
        let first = self.derived.bind(key);
        if first
            || (of == ConditionOf::Caller
                && !self.expected_versions.iter().any(|(part, k, _, o)| {
                    *part == Partition::Schema && k == key && *o == ConditionOf::Caller
                }))
        {
            self.expect(Partition::Schema, key, version, of)?;
        }
        Ok(())
    }

    /// Stage one membership change in a DERIVED index, of a node or of one
    /// version of a temporal node (`owner`): the entry effects go to the
    /// write buffer, as for any index, so this transaction reads them and its
    /// unique values conflict with a concurrent writer of the same value; the
    /// unit logs the change as sealed work under `binding` instead of the
    /// entries. `old` is the membership before this change, `new` the one
    /// after.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::put`] and [`Self::delete`].
    pub fn stage_derived(
        &mut self,
        binding: &coordinode_core::txn::proposal::IndexBinding,
        owner: coordinode_core::index::derive::EntryOwner,
        old: Option<Vec<coordinode_core::graph::types::Value>>,
        new: Option<Vec<coordinode_core::graph::types::Value>>,
        effects: &[coordinode_core::index::derive::EntryEffect],
    ) -> StorageResult<()> {
        for effect in effects {
            match &effect.value {
                Some(value) => self.put(Partition::Idx, &effect.key, value)?,
                None => self.delete(Partition::Idx, &effect.key)?,
            }
        }
        self.derived.stage(
            binding,
            owner,
            old,
            new,
            effects.iter().map(|e| e.key.clone()),
        );
        Ok(())
    }

    /// The committed version of a record now, the number
    /// [`Self::expect_version`] compares against. See
    /// [`StorageEngine::record_version`].
    pub fn record_version(&self, part: Partition, key: &[u8]) -> StorageResult<Option<u64>> {
        self.engine.record_version(part, key)
    }

    /// The condition a catalog write on the record names now. See
    /// [`StorageEngine::record_condition`].
    pub fn record_condition(&self, part: Partition, key: &[u8]) -> StorageResult<Option<u64>> {
        self.engine.record_condition(part, key)
    }

    /// The engine this attempt reads and commits to.
    pub fn engine(&self) -> &'a StorageEngine {
        self.engine
    }

    /// The schema generation this attempt evaluates its predicates under.
    ///
    /// A writer stamps it on every claim it states, which is why it is read
    /// once per attempt rather than once per claim: two claims of one attempt
    /// that disagreed about the generation would describe two attempts.
    pub fn schema_generation(&self) -> u64 {
        self.schema_generation
    }

    /// Record that this attempt changes a schema definition.
    ///
    /// The generation moves when the change lands, not when it is staged, so
    /// an attempt that is refused or rolled back invalidates nothing.
    pub fn note_schema_change(&mut self) {
        self.schema_changed = true;
    }

    /// Whether this attempt carries private catalog changes. A stateless
    /// parallel reader cannot resolve those through committed storage alone.
    pub fn has_schema_changes(&self) -> bool {
        self.schema_changed
    }

    /// Record that this attempt stages the removal of an index definition, so
    /// a commit of any other pays nothing to learn that it drops none.
    pub fn note_definition_removal(&mut self) {
        self.removes_definitions = true;
    }

    /// Whether the removal of an index definition was staged by this attempt.
    /// The staged writes say which ones it leaves removed.
    pub fn removes_definitions(&self) -> bool {
        self.removes_definitions
    }

    /// The conditions stated so far.
    pub fn claims(&self) -> &ClaimSet {
        &self.claims
    }

    /// Both cardinality measures of the scope of `node`'s `edge_type` edges
    /// in `direction`, as this attempt would leave it: the latest committed
    /// edges with its staged writes applied, counted by logical identity.
    /// `None` when the scope cannot be counted exactly: a temporal type,
    /// whose bound holds over valid time, or a discriminated pair adjacent
    /// with no instance behind it.
    ///
    /// The count is an observation, not a guarantee: a commit landing after
    /// it can change it. An attempt whose result depends on a bound states a
    /// `CardinalityBound` claim, which the commit decides against the state
    /// it lands on.
    ///
    /// # Errors
    ///
    /// A stored posting, entry or definition does not decode, a read fails,
    /// or the budget this attempt's writes are charged to does not cover it.
    pub fn incident_count(
        &self,
        node: coordinode_core::graph::node::NodeId,
        edge_type: &str,
        direction: coordinode_core::txn::invariant::Direction,
    ) -> StorageResult<Option<coordinode_core::graph::cardinality::IncidentCount>> {
        crate::engine::cardinality::enumerated_count(
            self.engine,
            node,
            edge_type,
            direction,
            &self.merge_adj_ops,
            &self.write_buffer,
            self.write_budget.as_deref(),
        )
    }

    /// Replay this transaction's own staged adjacency operands onto `plist`,
    /// in the order they were staged, so a read sees its own writes the way
    /// the commit will apply them. `charge` pays for the list where it grows.
    ///
    /// # Errors
    ///
    /// The budget's refusal.
    pub fn apply_staged_adj(
        &self,
        adj_key: &[u8],
        plist: &mut PostingList,
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> Result<(), coordinode_core::budget::BudgetStop> {
        for (key, op) in &self.merge_adj_ops {
            if key.as_slice() != adj_key {
                continue;
            }
            match op {
                AdjOp::Add(uid) => {
                    plist.insert_charged(*uid, charge)?;
                }
                AdjOp::Remove(uid) => {
                    plist.remove(*uid);
                }
            }
        }
        Ok(())
    }

    /// Buffer a node merge operand (pre-encoded document delta) at `node_key`.
    /// A delta carries no labels, so the node's labels before the attempt
    /// are recorded for the change feed first ([`Self::note_node_basis`]).
    ///
    /// # Errors
    ///
    /// A storage failure reading those labels. A write the budget refuses is
    /// recorded instead and fails the statement and the commit.
    pub fn push_node_delta(&mut self, node_key: Vec<u8>, operand: Vec<u8>) -> StorageResult<()> {
        self.note_node_basis(&node_key, None)?;
        let unpaid = operand.capacity();
        self.stage_node_delta(node_key, operand, unpaid);
        Ok(())
    }

    /// Buffer a node merge operand once its key, what the map grows by for it
    /// and the `unpaid` bytes of its own are paid for. Returns whether they
    /// were.
    fn stage_node_delta(&mut self, node_key: Vec<u8>, operand: Vec<u8>, unpaid: usize) -> bool {
        let growth = match self.write_budget {
            Some(_) => {
                let held = self.merge_node_deltas.len();
                self.room.node_deltas.growth::<Vec<u8>, Vec<u8>>(held)
            }
            None => 0,
        };
        if self
            .admit_staged(growth + NodeDeltas::key_bytes(&node_key) + unpaid)
            .is_err()
        {
            return false;
        }
        self.room.node_deltas.add(growth);
        if let Some(held) = &mut self.held_bytes {
            *held += node_key.len() + operand.len();
        }
        self.merge_node_deltas.push(node_key, operand);
        true
    }

    /// Withdraw the node merge operands buffered at `node_key`: a whole
    /// write of the record that has them already follows.
    pub fn drop_node_deltas(&mut self, node_key: &[u8]) {
        let own_from = self.earlier.as_ref().map_or(0, |earlier| earlier.deltas);
        let (mut staged, mut freed) = (self.merge_node_deltas.len(), 0);
        let room = &mut self.room.node_deltas;
        let held = &mut self.held_bytes;
        self.merge_node_deltas
            .remove(node_key, |place, bytes, operand_len| {
                room.remove::<Vec<u8>, Vec<u8>>(staged);
                staged -= 1;
                if let Some(held) = held {
                    *held -= node_key.len() + operand_len;
                }
                if place >= own_from {
                    freed += bytes;
                }
            });
        self.give_back(freed);
    }

    /// [`Self::push_node_delta`] of an operand `paid` pays for already. On
    /// the budget that pays for this transaction's writes the operand stays
    /// paid by that charge from here on, so its memory is never counted
    /// twice nor, meanwhile, not at all; a charge on another budget, or one
    /// smaller than the operand, is held until the write is admitted whole.
    /// What `paid` holds beyond the operand is given back first.
    ///
    /// # Errors
    ///
    /// As [`Self::push_node_delta`].
    pub fn push_paid_node_delta(
        &mut self,
        node_key: Vec<u8>,
        operand: Vec<u8>,
        paid: coordinode_core::budget::MemoryCharge<'_>,
    ) -> StorageResult<()> {
        let budget = self.write_budget.clone();
        // Dropped before the budget it may be handed over to, and after the
        // operand it pays for.
        let (mut paid, operand) = (paid, operand);
        let held = operand.capacity() as u64;
        if let Some(rest) = paid.bytes().checked_sub(held) {
            paid.shrink(rest);
        }
        self.note_node_basis(&node_key, None)?;
        let mut own = budget.as_deref().map(|budget| budget.empty_charge());
        let handed = own
            .as_mut()
            .is_some_and(|own| paid.transfer(held, own).is_ok());
        let unpaid = if handed { 0 } else { operand.capacity() };
        if self.stage_node_delta(node_key, operand, unpaid)
            && let Some(own) = own
        {
            own.keep_until_query_ends();
        }
        Ok(())
    }

    /// Buffer a commutative counter increment at `counter_key` (statistics
    /// counters, degree caches). Applied at commit as a `CounterMerge`
    /// operand; not OCC-tracked. Deltas to the same key COALESCE (summed),
    /// so bulk statements stage one entry per distinct counter, and a key
    /// already present is found by slice lookup without allocating.
    /// A sum that leaves `i64` is recorded here and refused at commit rather
    /// than staged: an operand that cannot be folded would otherwise be
    /// acknowledged and then fail in a compaction, where the caller is long
    /// gone and the partition stops making progress. The decision belongs
    /// before the durable promise, and this is where it can still be made.
    pub fn push_counter_delta(&mut self, counter_key: &[u8], delta: i64) {
        if delta == 0 {
            return;
        }
        if let Some(sum) = self.merge_counter_deltas.get_mut(counter_key) {
            match sum.checked_add(delta) {
                Some(next) => *sum = next,
                None => {
                    if self.counter_overflow.is_none() {
                        self.counter_overflow = Some(counter_key.to_vec());
                    }
                }
            }
        } else {
            let slots = self.merge_counter_deltas.capacity();
            let growth =
                table_growth::<(Vec<u8>, i64)>(self.merge_counter_deltas.len(), slots) as usize;
            // A refused write is recorded and fails the statement and the
            // commit.
            if self.admit_staged(growth + counter_key.len()).is_err() {
                return;
            }
            self.merge_counter_deltas
                .insert(counter_key.to_vec(), delta);
            if growth > 0 && self.write_budget.is_some() {
                let held = self.merge_counter_deltas.capacity();
                let left = std::mem::replace(&mut self.room.counter_slots, held);
                let freed = table_bytes::<(Vec<u8>, i64)>(left);
                self.give_back(freed as usize);
            }
        }
    }

    /// How completely the keys this attempt registers (`scope`) describe its
    /// effects, from what its commit already computed: whether it carries
    /// merge operands (node deltas included), and whether its kept-count plan
    /// is empty. Only a reader of node rows can use the answer, so only one
    /// node row registered is looked at further; it is the attempt's one
    /// effect only when nothing the registered key leaves out comes with it
    /// (another record, merge operands, kept counts sealed in later, range
    /// removals, stamped history, derived maintenance, catalog commands,
    /// created tables, rows of tables).
    fn footprint(
        &self,
        scope: &[crate::engine::pending::TreeKey],
        has_merge_ops: bool,
        counts_empty: bool,
    ) -> crate::engine::pending::Footprint {
        use crate::engine::pending::Footprint;
        let one_node_row = matches!(
            scope,
            [(tree, _)] if matches!(tree.part, Partition::Node | Partition::NodeHistory)
        ) && self.write_buffer.len() == 1;
        if one_node_row
            && !has_merge_ops
            && counts_empty
            && self.range_removals.is_empty()
            && self.stamped.is_empty()
            && self.derived.is_empty()
            && self.catalog_changes.is_empty()
            && !self.changes_tables()
            && !self.stages_table_rows()
        {
            Footprint::SinglePoint
        } else {
            Footprint::Unknown
        }
    }

    /// Whether any merge operand (adjacency, node delta, or counter delta) is
    /// buffered. Used by the commit path's read-only fast exit.
    pub fn has_pending_merges(&self) -> bool {
        !self.merge_adj_ops.is_empty()
            || !self.merge_node_deltas.is_empty()
            || !self.merge_counter_deltas.is_empty()
    }

    /// Leave the open transactions a schema change waits for
    /// ([`StorageEngine::await_transactions_through`](crate::engine::core::StorageEngine::await_transactions_through)),
    /// when this transaction has staged nothing: a statement that waits for
    /// the index build it started would otherwise wait for itself. A
    /// transaction holding staged writes stays, since an index built past it
    /// would miss them. Returns whether it left.
    pub fn release_from_schema_waits(&mut self) -> bool {
        let staged = !self.write_buffer.is_empty()
            || self.has_pending_merges()
            || !self.range_removals.is_empty()
            || !self.stamped.is_empty()
            || self.stages_table_rows();
        if staged {
            return false;
        }
        self.open = None;
        true
    }

    /// Borrow the buffered adjacency operands in the order they were staged.
    pub fn merge_adj_ops(&self) -> &[(Vec<u8>, AdjOp)] {
        &self.merge_adj_ops
    }

    /// The document deltas staged for node records, each still to be applied
    /// to what its record reads as.
    pub fn node_deltas(&self) -> &NodeDeltas {
        &self.merge_node_deltas
    }

    /// Drop any buffered adjacency adds/removes for `adj_key`. Used when a
    /// node-delete cascade tombstones the posting list — pending merge
    /// operands must not resurrect it.
    pub fn drop_adj_merges(&mut self, adj_key: &[u8]) {
        let staged = self.merge_adj_ops.len();
        let earlier = self.earlier.as_mut().map(|earlier| &mut earlier.adj_ops);
        let dropped = withdraw(&mut self.merge_adj_ops, earlier, |(key, _)| {
            (key == adj_key).then(|| key.capacity())
        });
        if let Some(held) = &mut self.held_bytes {
            *held -= (staged - self.merge_adj_ops.len()) * (adj_key.len() + ADJ_OPERAND);
        }
        self.give_back(dropped);
    }

    /// Base adjacency point read: `read` gets the value in `Partition::Adj` at
    /// the adjacency snapshot (AS-OF) if set, else the latest, in place.
    /// Bypasses the write buffer and OCC tracking: adjacency is commutative, so
    /// the edge layer overlays buffered merge operands (and any buffered point
    /// tombstone) on top of this itself.
    pub fn with_adj_base<R>(
        &self,
        key: &[u8],
        read: impl FnOnce(Option<&[u8]>) -> R,
    ) -> StorageResult<R> {
        match self.adj_snapshot {
            Some(snap) => self
                .engine
                .with_snapshot_value(&snap, Partition::Adj, key, read),
            None => Ok(read(self.engine.get(Partition::Adj, key)?.as_deref())),
        }
    }

    /// Base adjacency prefix scan, snapshot-aware (see [`Self::with_adj_base`]).
    /// Returns owned `(key, value)` pairs in key order, no buffer overlay.
    pub fn adj_base_prefix_scan(&self, prefix: &[u8]) -> StorageResult<Vec<KvPair>> {
        match self.adj_snapshot {
            Some(snap) => Ok(self
                .engine
                .snapshot_prefix_scan(&snap, Partition::Adj, prefix)?
                .into_iter()
                .map(|(k, v)| (k, v.to_vec()))
                .collect()),
            None => {
                let iter = self.engine.prefix_scan(Partition::Adj, prefix)?;
                let mut results: Vec<KvPair> = Vec::new();
                for guard in iter {
                    let (k, v) = guard.into_inner()?;
                    results.push((k.to_vec(), v.to_vec()));
                }
                Ok(results)
            }
        }
    }

    /// Flush the transaction: assign a commit timestamp, run OCC conflict
    /// detection against the read-set, and apply all buffered point writes +
    /// commutative merge operands under the effective write concern.
    ///
    /// This is the single Layer-3 commit locus: OCC validation,
    /// `commit_ts` assignment, write-concern fan-out, and the Raft proposal
    /// pipeline all live here. Adjacency (`adj:`) keys bypass conflict checking
    /// because posting-list operations are commutative merge operands.
    ///
    /// Returns the commit timestamp used plus the committed Raft index on the
    /// pipeline path. A transaction that writes nothing returns, in its place,
    /// the receipt of what its view saw (see
    /// [`Deployment::view_receipt`](crate::engine::core::Deployment::view_receipt));
    /// one without a clock returns `None`.
    pub fn commit(&mut self, ctx: &CommitContext<'_>) -> Result<CommitOutcome, CommitError> {
        self.commit_as(ctx, None)
    }

    /// [`Self::commit`] for an attempt whose nodes `judge` holds to the rules
    /// in force ([`crate::engine::pending::PendingCommits::judging_rules`]).
    /// When they changed since the attempt was judged, it judges every node the
    /// attempt leaves ([`Self::take_post_state_checks`]) again before the attempt
    /// is admitted, outside every lock and with nothing reserved, so it may
    /// wait; what it refuses is the commit's refusal, with nothing applied.
    /// Rules that stand cost one comparison at the admission, rules changed
    /// elsewhere a look at which.
    ///
    /// # Errors
    ///
    /// As [`Self::commit`]; what `judge` answers.
    pub fn commit_judged(
        &mut self,
        ctx: &CommitContext<'_>,
        judge: &mut Judge<'_, 'a>,
    ) -> Result<CommitOutcome, CommitError> {
        self.commit_as(ctx, Some(judge))
    }

    fn commit_as(
        &mut self,
        ctx: &CommitContext<'_>,
        judge: Option<&mut Judge<'_, 'a>>,
    ) -> Result<CommitOutcome, CommitError> {
        // Its last statement is done: nobody asks the size again, and the
        // commit folds and rebases what is buffered.
        self.held_bytes = None;
        let mut handed_over = false;
        let outcome = self.commit_writes(ctx, judge, &mut handed_over);
        // The table trees follow the outcome while the set of them is still
        // held: a capture sees the catalog and the trees agree.
        #[cfg(feature = "columnar")]
        if !self.tables.is_empty() {
            match &outcome {
                Err(refused) if !handed_over || refused.applied_nothing() => self.tables.undo(),
                _ => self.tables.settle(self.engine),
            }
        }
        outcome
    }

    /// [`Self::commit`] but for the table trees. `handed_over` is set once
    /// the writes are given to the log or the engine: a failure after that
    /// says by itself whether they applied.
    fn commit_writes(
        &mut self,
        ctx: &CommitContext<'_>,
        judge: Option<&mut Judge<'_, 'a>>,
        handed_over: &mut bool,
    ) -> Result<CommitOutcome, CommitError> {
        #[cfg(feature = "stage-timing")]
        let stage_at = std::time::Instant::now();
        self.refuse_uncommittable()?;
        let has_writes = self.stages_writes() || !self.catalog_changes.is_empty();
        if has_writes && !self.pressure_exempt {
            self.pass_write_pressure()?;
        }
        let Some(oracle) = self.oracle else {
            return self.commit_without_clock();
        };
        if !has_writes {
            return self.commit_read_only();
        }
        let has_merge_ops = self.has_pending_merges();
        // History becomes visible only in a store whose domain is bound.
        if !self.stamped.is_empty() {
            self.found_history_domain(oracle, ctx)?;
        }
        // A bound operation is not checked here: the caller refuses a settled
        // retry before running its statements, the binding decides at the
        // apply, and the check after the commit reports a unit it refused.
        // Checking here too would read both records on every bound write to
        // catch only a retry racing this very attempt.

        // Protection is installed here, in one place, and nothing of this
        // attempt is applied until all of it is: the conditions it declared,
        // the timestamp it will land at, and the keys it will write. They
        // were once taken apart, the conditions at the top of the commit and
        // the keys much later, with the admission checks and the mutation
        // building in between; no schedule could tell the two forms apart,
        // since the apply follows both either way, but an attempt that failed
        // in between held a reservation it had no use for, and a reader of
        // this function had to reconstruct that the two belonged together.
        // The schemas the attempt read become conditions only now that it is
        // known to write: a write was validated under them, a read was not.
        self.claim_schema_reads();
        self.fold_node_deltas_into_writes()?;
        // The pairs whose kept counts this commit changes, claimed with the
        // rest so no other count of them is decided beside it.
        let budget = self.write_budget.clone();
        let types = crate::engine::cardinality::touched_types(
            &self.merge_adj_ops,
            &self.write_buffer,
            budget.as_deref(),
        )?;
        let mut counts = crate::engine::cardinality::plan(
            self.engine,
            &types,
            &self.merge_adj_ops,
            &self.write_buffer,
            budget.as_deref(),
        )?;
        let under = self
            .written_definitions(&types.list, budget.as_deref())
            .map_err(CommitError::Budget)?;
        // Before the timestamp, as the unique values below: the walk over a
        // large write holds up no snapshot.
        let rests_on = self.hold_to_definitions(&types.list, budget.as_deref())?;
        drop(types);
        // Held to the end of the commit: it pays for the copy of these claims
        // among the attempts in flight.
        let _in_flight = self
            .state_written(&counts, under, budget.as_deref())
            .map_err(CommitError::Budget)?;
        self.protect_records(rests_on)
            .map_err(CommitError::Budget)?;
        self.state_bound_trends();
        // Before the timestamp: every snapshot taken after it waits for this
        // commit to land, so a long read here would hold up all of them.
        if let Err(held) = self.decide_uncovered_uniques() {
            // Held by a match the attempt missed, the value is no violation:
            // what the attempt has to do is find that match.
            self.check_sought_absent()?;
            return Err(held);
        }
        // One allowance for the whole turn: the time spent waiting on the
        // claims is not given again to the wait on the keys. An allowance past
        // the clock's range waits until the command's own stop.
        let overlap_until = self.overlap_wait.map(|wait| {
            let now = std::time::Instant::now();
            now.checked_add(wait)
                .unwrap_or_else(|| now + std::time::Duration::from_secs(u64::from(u32::MAX)))
        });
        let AdmittedAttempt {
            mut reservation,
            scope,
            commit_ts,
            admission,
        } = self.admit_attempt(
            oracle,
            judge,
            has_merge_ops,
            counts.is_empty(),
            overlap_until,
            // A statement's commit waits no longer than the statement may.
            budget.as_deref(),
        )?;

        // The count changes, taken against the pairs as they stand now that
        // no other count of them can land: derived before the bounds are
        // decided, which read the counts these changes leave.
        // They are the attempt's own, never the transaction's: one refused
        // below leaves nothing a later one would count twice.
        if !counts.is_empty() {
            counts
                .derive_changes(self.engine, &self.write_buffer, budget.as_deref())?
                .map_err(|reason| CommitError::InvariantRefused { reason })?;
        }

        // Before the claims: a match the attempt did not see can hold a unique
        // value it takes too, or be the pair it read as not adjacent, and what
        // it has to do then is find that match.
        self.check_sought_absent()?;

        // Both halves of the condition check, now that the protection is
        // installed: the registry saw the attempts in flight beside this one,
        // and this sees the state they have all committed. Neither is
        // sufficient alone, and the evaluation reads storage, so it belongs
        // outside the tables rather than inside them.
        self.check_claims(counts.changes())?;

        // Records written on the condition of their version. Checked here,
        // under the same admission as the write set, because this is where
        // the answer is still true when the writes land: the written keys
        // and the guarded ones are registered, so nobody else can move these
        // records in between.
        self.check_expected_versions()?;

        // Records read for update: the version this transaction built on
        // must still be the one there, so a write of one since the view it
        // was read from refuses the commit, as a write of a written record
        // does below. Checked here, under the admission that guards them.
        self.check_protected_reads()?;

        self.check_written_scope(scope)?;

        // The trees the staged rows go into, before the unit reaches the log:
        // the claims on the tables' definitions keep them there from here.
        #[cfg(feature = "columnar")]
        self.tables
            .check_staged(self.engine, self.read_ts.as_raw())?;

        // Take the buffered point writes; the commit below applies and
        // replicates them. The rules this attempt settles go with them only
        // here, so an attempt refused above has staged none; `settle_rule`
        // paid for them.
        let mut wb = std::mem::take(&mut self.write_buffer);
        for rule in std::mem::take(&mut self.settled_rules) {
            wb.insert(rule.record, Some(rule.value));
        }

        // A write concern the group cannot honour is refused before anything is
        // written; the member count is checked at the pipeline, which knows it.
        ctx.write_concern
            .validate(None)
            .map_err(|e| CommitError::Serialization(e.to_string()))?;

        // Every write concern takes this one path. It decides when the caller
        // is answered, never whether or how the write is applied: w:0 is not
        // waited for, and a volatile `j` (memory, cache) is answered before
        // its log entry is synced, but the write is logged, applied and
        // replicated like any other. A commit applied to this member alone
        // would be a record no other member ever sees, on a follower and on
        // the leader alike.
        //
        // When a pipeline is configured, mutations are packaged into a
        // RaftProposal and sent through the pipeline; `w` decides how many
        // members must hold the entry before the pipeline returns, `j` in
        // what state. In single-node mode every `w` is satisfied by the local
        // apply.
        //
        // When no pipeline is configured, mutations are written directly to
        // the engine.
        // One mutation list for both application paths below: proposed
        // through the pipeline, or applied directly at commit_ts.
        let mut mutations = self.seal_stamped_unit(wb, counts.take_changes(), commit_ts);

        let mut applied_index: Option<u64> = None;
        // Whether no log holds the writes once they are applied.
        let mut unlogged = false;
        let attempt;
        if let (Some(pipeline), Some(id_gen)) = (ctx.pipeline, ctx.id_gen) {
            let id = id_gen.next();
            attempt = id.as_raw();
            mutations.extend(self.operation_binding(attempt));
            let proposal = RaftProposal {
                id,
                mutations,
                commit_ts,
                start_ts: self.read_ts,
                // Work that gives room back (a consumer's progress, orphan
                // collection) is the store's own: every member that takes
                // the entry admits it from its recovery reserve.
                bypass_rate_limiter: crate::engine::footprint::reclaiming(),
            };
            // The proposal carries every write of the commit, so the entry
            // carrying it may close the bound past it. The conditions go with
            // the keys: both protect the writes until they apply. Everything
            // this attempt read, for its values and for the checks above, it
            // read since it opened: a leader of a later term refuses it.
            admission.seal(proposal.id, reservation.take(), Some(self.opened_in));

            // The wait is bounded by wtimeout when one is set. Per MongoDB:
            // on timeout the data is NOT rolled back, the proposal may still
            // commit after the timeout fires. In embedded/single-node mode the
            // default pipeline applies at once and the timeout is moot.
            #[cfg(feature = "stage-timing")]
            crate::stage_timing::record("txn.prepare", stage_at);
            #[cfg(feature = "stage-timing")]
            let proposed_at = std::time::Instant::now();
            *handed_over = true;
            let outcome = pipeline
                .propose_with_concern(&proposal, ctx.write_concern)
                .map_err(proposal_err_to_commit)?;
            #[cfg(feature = "stage-timing")]
            crate::stage_timing::record("txn.propose", proposed_at);
            // Record the committed Raft index of this write so the gRPC layer
            // can return it as the causal operationTime token. `None` in
            // local/embedded mode (no Raft log).
            applied_index = outcome.applied_index;
        } else {
            // Direct-write path (no pipeline configured): the same single-seqno
            // apply the pipelines perform, at this transaction's commit_ts,
            // journalled first, as far as `j` asks, when the engine keeps a
            // journal. The commit timestamp is unique to this attempt, so it
            // names it.
            attempt = commit_ts.as_raw();
            mutations.extend(self.operation_binding(attempt));
            self.apply_directly(
                &mutations,
                commit_ts,
                ctx.write_concern.journal,
                handed_over,
            )?;
            unlogged = !self.engine.has_journal();
        }

        // Released where the writes become local state, not where the caller
        // is answered. The registration exists to close the window between
        // validating against committed state and being part of it; holding it
        // through a replication wait would pin every reader's snapshot on this
        // node for as long as the slowest member takes to acknowledge, which
        // is durability, not visibility. A concern answered before the entry
        // applies here leaves both to the hand-over, which releases them when
        // it does; so does a proposal given up on above. The claims are
        // released at the same point: held through the fsync below, they
        // refused an attempt that only had to be judged against the state
        // these writes left.
        drop(admission);
        drop(reservation);

        // The binding decided where the unit applied: another attempt of the
        // operation may have taken effect since the caller's check, and then
        // this one applied nothing, a change of the schema included.
        let took_effect = match self.operation {
            Some((op, intent)) => self.check_operation(op, intent, attempt),
            None => Ok(()),
        };
        // Readers see the change from the apply on: announced before the sync
        // below, which may take long or fail, neither of which takes it back.
        if !matches!(&took_effect, Err(refused) if refused.applied_nothing()) {
            self.publish_schema_change();
        }
        // Before the answer of a settled operation too: the record of it that
        // was read may be another attempt's, in the tables and not synced yet.
        if unlogged {
            self.sync_unlogged(ctx.write_concern)?;
        }
        took_effect?;
        #[cfg(feature = "stage-timing")]
        crate::stage_timing::record("txn.commit", stage_at);
        Ok(CommitOutcome {
            commit_ts: Some(commit_ts),
            applied_index,
        })
    }

    /// Reserve the conditions of this attempt and register the scope it is
    /// about to write together with the timestamp it will land at, both held
    /// until its writes are there. `has_merge_ops` and `uncounted` say what
    /// kinds of effect it has; `overlap_until` and `stop` bound every wait.
    ///
    /// Validation after this reads committed state, and a commit in flight is
    /// exactly what committed state does not contain yet. Without this
    /// registration two commits validate in the same window, each finding
    /// the other's keys untouched, and both apply: the later one replaces
    /// the earlier, which is the lost update first-committer-wins exists to
    /// prevent. Registering first is what leaves no interval in which a
    /// writer sees neither the effect nor the obligation.
    fn admit_attempt(
        &mut self,
        oracle: &TimestampOracle,
        mut judge: Option<&mut Judge<'_, 'a>>,
        has_merge_ops: bool,
        uncounted: bool,
        overlap_until: Option<std::time::Instant>,
        stop: Option<&coordinode_core::budget::QueryBudget>,
    ) -> Result<AdmittedAttempt<'a>, CommitError> {
        let pending = self.engine.pending_commits();
        let wait = match overlap_until {
            Some(until) if self.overlap_in_turn => {
                crate::engine::pending::AdmissionWait::InTurn(until)
            }
            Some(until) => crate::engine::pending::AdmissionWait::Waiting(until),
            None => crate::engine::pending::AdmissionWait::Refuse,
        };
        loop {
            // Rules changed since it was judged: the nodes it leaves are
            // judged by those in force, before anything is reserved, since
            // the judging may wait for what only another commit settles.
            if let Some(judge) = judge.as_deref_mut()
                && self.is_outdated()
            {
                let keys = self.take_post_state_checks().map_err(CommitError::Budget)?;
                judge(self, keys)?;
                self.claim_schema_reads();
            }
            let reservation = self.reserve_conditions(overlap_until, stop)?;
            let scope = self.written_scope();
            let guards = self.guarded_records(&scope);
            let rules = self.settled_rule_keys();
            let changed = |versions: &_| self.rules_changed_where_written(versions);
            let effects = crate::engine::pending::CommitEffects {
                owner: self.effect_owner(),
                footprint: if self.settled_rules.is_empty() {
                    self.footprint(&scope, has_merge_ops, uncounted)
                } else {
                    crate::engine::pending::Footprint::Unknown
                },
                judged: judge.is_some().then_some(crate::engine::pending::Judged {
                    under: self.judged_under,
                    changed: &changed,
                }),
                rules: rules.clone(),
                changes: self
                    .settled_rules
                    .iter()
                    .map(|rule| rule.scope.clone())
                    .collect(),
            };
            match pending.admit(
                || oracle.next().as_raw(),
                scope.clone(),
                guards,
                effects,
                wait,
                stop,
            ) {
                // A rule settled otherwise since it was judged, or whose
                // ground moved: withdrawn, this attempt changed the rules
                // where it writes and is judged by them as they stand now.
                Ok((_, admission)) if !self.settled_rules_stand()? => {
                    drop(admission);
                    if judge.is_none() {
                        return Err(admission_refusal_to_commit(
                            crate::engine::pending::Refusal::RulesChanged,
                        ));
                    }
                }
                Ok((commit_ts, admission)) => {
                    return Ok(AdmittedAttempt {
                        reservation,
                        scope,
                        commit_ts: Timestamp::from_raw(commit_ts),
                        admission,
                    });
                }
                Err(crate::engine::pending::Refusal::RulesChanged) => {}
                // Another commit holds a record of a rule this one settles:
                // once it ended, this one goes on by what it left. The
                // conditions are let go meanwhile, so a catalog change that
                // conflicts with them is not kept waiting too.
                Err(crate::engine::pending::Refusal::RuleHeld) => {
                    drop(reservation);
                    pending
                        .await_rules(&rules, wait, stop)
                        .map_err(admission_refusal_to_commit)?;
                }
                Err(refusal) => return Err(admission_refusal_to_commit(refusal)),
            }
        }
    }

    /// Check the conditions this attempt declared against committed state,
    /// `kept_counts` being the changes it makes to the kept counts.
    fn check_claims(&mut self, kept_counts: &CountChanges) -> Result<(), CommitError> {
        if self.claims.is_empty() {
            return Ok(());
        }
        let Err(refused) = self.evaluate_claims(kept_counts) else {
            return Ok(());
        };
        // Judged against the definition in force, which may not be the
        // one the attempt read: then the attempt lost to that change and
        // contradicts nothing it knew of.
        if matches!(
            refused,
            CommitError::DefinitionContradicted { .. }
                | CommitError::ImplicationContradicted { .. }
        ) {
            self.check_expected_versions()?;
        }
        Err(refused)
    }

    /// Apply `mutations` to the engine at `commit_ts`, through its journal
    /// when it keeps one. `handed_over` is set once they are given to it.
    fn apply_directly(
        &self,
        mutations: &[Mutation],
        commit_ts: Timestamp,
        journal: Journal,
        handed_over: &mut bool,
    ) -> Result<(), CommitError> {
        if self.engine.has_journal() {
            *handed_over = true;
            self.engine
                .commit_logged(mutations, commit_ts.as_raw(), journal)?;
        } else {
            let _admitted = self.engine.admit_write(mutations)?;
            *handed_over = true;
            self.engine
                .apply_proposal_at(mutations, commit_ts.as_raw())?;
        }
        Ok(())
    }

    /// Make writes that were applied to the tables, and are in no log, durable
    /// when `concern` promises it. The apply itself syncs nothing, whatever
    /// the engine's flush policy, so persisting the tables is what makes the
    /// promise of `j: journal` true. A caller that waits for nobody (`w: 0`)
    /// is not held for it.
    fn sync_unlogged(&self, concern: &WriteConcern) -> Result<(), CommitError> {
        if concern.journal == Journal::Journal && !concern.w.is_fire_and_forget() {
            self.engine
                .persist()
                .map_err(|e| CommitError::Serialization(format!("journal fsync failed: {e}")))?;
        }
        Ok(())
    }

    /// Make the schemas read so far conditions of the commit, if it writes.
    /// The reads stay named: they are where this attempt writes nodes
    /// ([`Self::rules_changed_where_written`]).
    fn claim_schema_reads(&mut self) {
        if self.stages_writes() {
            for read in self.schema_reads.claims() {
                self.claims.insert(read.clone());
            }
        }
    }

    /// The records of the rules this attempt settles.
    fn settled_rule_keys(&self) -> crate::engine::pending::RuleKeys {
        let mut keys = crate::engine::pending::RuleKeys::default();
        for rule in &self.settled_rules {
            let (part, key) = &rule.record;
            keys.written.push((self.tree_of(*part), key.clone()));
            for (part, key, _) in &rule.rests_on {
                keys.rests_on.push((self.tree_of(*part), key.clone()));
            }
        }
        keys
    }

    /// Whether every rule this attempt settles is still unsettled and rests
    /// on what it was judged to. Asked under the admission holding their
    /// records, so the answer stands until the writes land.
    fn settled_rules_stand(&self) -> Result<bool, CommitError> {
        for rule in &self.settled_rules {
            let (part, key) = &rule.record;
            if self.engine.record_condition(*part, key)?.is_some() {
                return Ok(false);
            }
            for (on, on_key, version) in &rule.rests_on {
                if self.engine.record_condition(*on, on_key)? != Some(*version) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Refuse an attempt that no state of the store would let commit.
    fn refuse_uncommittable(&self) -> Result<(), CommitError> {
        // An operand whose fold cannot succeed is refused here, where the
        // caller is still listening, rather than acknowledged and then met
        // again in a compaction that has nowhere to report it.
        if let Some(key) = &self.counter_overflow {
            return Err(CommitError::CounterOverflow {
                key: String::from_utf8_lossy(key).into_owned(),
            });
        }
        // Writes past a refusal were never staged: committing the rest would
        // apply part of what a statement meant to write.
        if let Some(stop) = self.budget_refusal {
            return Err(CommitError::Budget(stop));
        }
        // An operation's binding decides its whole unit against the records
        // of the operation, a catalog change against the catalog: the two are
        // not decided in one unit.
        if self.operation.is_some() && !self.catalog_changes.is_empty() {
            return Err(CommitError::Serialization(
                "a catalog change does not commit under a client operation".into(),
            ));
        }
        // Likewise work every member would refuse to derive.
        self.derived
            .check_fan_out(crate::engine::MAX_DERIVED_EFFECTS)
            .map_err(|limit| CommitError::IndexFanOut { limit })
    }

    /// The write-admission gate: under Stop pressure (storage over its
    /// compaction-debt stop threshold) a commit carrying writes is rejected
    /// before anything is applied, as a retryable error. One relaxed atomic
    /// load; the Raft apply path never goes through here, so committed
    /// entries are never gated.
    fn pass_write_pressure(&self) -> Result<(), CommitError> {
        use crate::engine::core::WritePressure;
        let pressure = self.engine.write_pressure();
        // The unit lands whole: the tables its rows go into weigh with the
        // partitions.
        #[cfg(feature = "columnar")]
        let pressure = pressure.worse(self.tables.pressure(self.engine));
        match pressure {
            WritePressure::Stop => return Err(CommitError::Backpressure),
            // Under slowdown a commit waits its turn at the write rate, so
            // writes slow down in bytes per second well before the stop
            // threshold sheds them.
            WritePressure::Slowdown => {
                let bytes: u64 = self
                    .write_buffer
                    .iter()
                    .map(|((_, key), value)| {
                        (key.len() + value.as_ref().map_or(0, Vec::len)) as u64
                    })
                    .sum();
                #[cfg(feature = "columnar")]
                let bytes = bytes + self.tables.staged_bytes() as u64;
                let delay = self.engine.write_slowdown_delay(bytes);
                if !delay.is_zero() {
                    std::thread::sleep(delay);
                }
            }
            WritePressure::None => {}
        }
        Ok(())
    }

    /// Finish a transaction without a clock: its puts went straight to the
    /// engine as they were made, its merge operands are applied here.
    fn commit_without_clock(&mut self) -> Result<CommitOutcome, CommitError> {
        if self.operation.is_some() {
            // Its point writes are already applied, unbound.
            return Err(CommitError::Serialization(
                "a client operation binds only a buffered transaction".into(),
            ));
        }
        if !self.catalog_changes.is_empty() {
            // Its point writes are already applied: nothing is left to
            // commit the change with in one unit.
            return Err(CommitError::Serialization(
                "a catalog change commits only with a buffered transaction".into(),
            ));
        }
        // No admission without a clock: the conditions are checked against
        // the state as it stands, as the writes are applied to it.
        self.check_expected_versions()?;
        // Its point writes are already applied, so no state before them is
        // left to count a transition from.
        let budget = self.write_budget.as_deref();
        let types = crate::engine::cardinality::touched_types(
            &self.merge_adj_ops,
            &self.write_buffer,
            budget,
        )?;
        let counts = crate::engine::cardinality::plan(
            self.engine,
            &types,
            &self.merge_adj_ops,
            &self.write_buffer,
            budget,
        )?;
        let counted = !counts.is_empty();
        drop((counts, types));
        if counted {
            return Err(CommitError::InvariantRefused {
                reason: "an edge type with kept cardinality counts is written only by a \
                         transactional commit"
                    .to_string(),
            });
        }
        let staged = std::mem::take(&mut self.merge_adj_ops);
        for (key, operand) in encode_staged_adj(&staged) {
            self.engine.merge(Partition::Adj, key, &operand)?;
        }
        for (key, operand) in self.merge_node_deltas.take() {
            self.engine.merge(Partition::Node, &key, &operand)?;
        }
        for (key, delta) in self.merge_counter_deltas.drain().filter(|(_, d)| *d != 0) {
            self.engine
                .merge(Partition::Counter, &key, &encode_counter_delta(delta))?;
        }
        #[cfg(feature = "columnar")]
        {
            self.tables
                .check_staged(self.engine, self.read_ts.as_raw())?;
            self.tables.write_rows(self.engine)?;
        }
        self.publish_schema_change();
        Ok(CommitOutcome {
            commit_ts: None,
            applied_index: None,
        })
    }

    /// Finish a transaction that writes nothing: there is nothing to admit
    /// or apply, but a condition the caller stated is still the answer it
    /// asked for. Checked against committed state now, which is where a
    /// commit with no writes takes effect.
    fn commit_read_only(&mut self) -> Result<CommitOutcome, CommitError> {
        self.check_expected_versions()?;
        // So is a read for update: a record read that way and changed since
        // is a conflict, writes or none.
        self.check_protected_reads()?;
        // Its receipt is what its view saw, by the rule a statement's
        // follows. The view is the snapshot it reads, not `read_ts`, which
        // names the attempt and can lie past both the view and every commit;
        // without a pinned snapshot it reads at `read_ts`. A view at 0 saw
        // nothing, and a receipt of 0 bounds nothing.
        let view = self.snapshot.unwrap_or(self.read_ts.as_raw());
        let receipt = self.engine.view_receipt(view).unwrap_or(0);
        Ok(CommitOutcome {
            commit_ts: Some(Timestamp::from_raw(receipt)),
            applied_index: None,
        })
    }

    /// Reserve the conditions this attempt declared, held until its writes
    /// are local state; `None` when it declared none.
    fn reserve_conditions(
        &self,
        overlap_until: Option<std::time::Instant>,
        stop: Option<&coordinode_core::budget::QueryBudget>,
    ) -> Result<Option<crate::engine::claims::Reservation>, CommitError> {
        if self.claims.is_empty() {
            return Ok(None);
        }
        let registry = self.engine.claim_registry();
        // A commit that waits for one in flight on its keys waits for one in
        // flight on its claims too: that commit's effect can already be
        // visible while its reservation is still held.
        let reserved = match overlap_until {
            Some(until) => registry.reserve_attempt_waiting(&self.claims, until, stop),
            None => registry.reserve_attempt(&self.claims),
        };
        reserved.map(Some).map_err(|refusal| match *refusal {
            // Its own deadline or cancellation, met while it waited.
            crate::engine::claims::ClaimRefusal::Stopped(stop) => CommitError::Budget(stop),
            refusal => CommitError::InvariantRefused {
                reason: format!("{refusal:?}"),
            },
        })
    }

    /// The tree `part` is reached in from this transaction's namespace. Keys
    /// carry no namespace, and the table of commits in flight is the
    /// deployment's, so the same bytes in another namespace's tree are
    /// another key, and a deployment partition's key is the same one
    /// whichever namespace writes it.
    fn tree_of(&self, part: Partition) -> crate::engine::scope::TreeId {
        crate::engine::scope::TreeId::reached_from(self.engine.namespace(), part)
    }

    /// The keys this attempt is about to write, each named with its tree.
    ///
    /// Commutative partitions stay out of it for the same reason they are
    /// exempt from [`Self::check_written_scope`]: their concurrency story is
    /// the merge operator, and having them here would serialise the
    /// super-node writes that path exists to keep parallel.
    ///
    /// A node document delta writes its record as surely as a whole write
    /// does, so its key is in the scope too: two attempts that change one
    /// node, in either form, are competing for it.
    fn written_scope(&self) -> Vec<crate::engine::pending::TreeKey> {
        let mut scope: Vec<crate::engine::pending::TreeKey> = self
            .write_buffer
            .keys()
            .filter(|(part, _)| !part.is_commutative())
            .map(|(part, key)| (self.tree_of(*part), key.clone()))
            .collect();
        let node_tree = self.tree_of(Partition::Node);
        // One record's deltas follow one another.
        let mut last: Option<&[u8]> = None;
        for (key, _) in self.merge_node_deltas.iter() {
            if last.replace(key) != Some(key)
                && !scope.iter().any(|(t, k)| *t == node_tree && k == key)
            {
                scope.push((node_tree, key.to_vec()));
            }
        }
        scope
    }

    /// The records this commit is conditioned on but does not write, `scope`
    /// being those it does. The condition is checked against committed state
    /// under the admission; registered with it, a commit in flight that
    /// writes one of them is refused, or refuses this one, instead of moving
    /// it after the check. The records read for update are guarded the same
    /// way: a commit in flight that writes one cannot land between their
    /// check and this commit.
    fn guarded_records(
        &self,
        scope: &[crate::engine::pending::TreeKey],
    ) -> Vec<crate::engine::pending::TreeKey> {
        let mut guards: Vec<crate::engine::pending::TreeKey> = self
            .expected_versions
            .iter()
            .map(|(part, key, _, _)| (self.tree_of(*part), key))
            .filter(|(tree, key)| !scope.iter().any(|(t, k)| t == tree && k == *key))
            .map(|(tree, key)| (tree, key.clone()))
            .collect();
        // The protected keys differ from one another, so only the conditioned
        // ones can repeat them. A large write protects many: each is looked
        // up among the writes rather than compared with all of them.
        let conditioned = guards.len();
        for protected in self.protected_reads.keys() {
            let (part, key) = protected;
            let tree = self.tree_of(*part);
            let written = self.write_buffer.contains_key(protected)
                || (*part == Partition::Node
                    && self.merge_node_deltas.iter().any(|(node, _)| node == key));
            if !written
                && !guards[..conditioned]
                    .iter()
                    .any(|(t, k)| *t == tree && k == key)
            {
                guards.push((tree, key.clone()));
            }
        }
        guards
    }

    /// First-committer-wins over the write set, the keys of `scope` (seqno
    /// probing, write keys only). Every mainstream engine conflicts on
    /// concurrent writes and never on stale reads at its default level:
    /// PostgreSQL and Oracle row-lock writers, MongoDB conflicts on a
    /// concurrently written document, Dgraph fingerprints mutations.
    /// Validating the read set instead is serializable-strength enforcement
    /// and lives behind the opt-in level and FOR UPDATE, not here: imposed by
    /// default it aborts every read-heavy transaction that raced any writer.
    ///
    /// Commutative partitions are exempt: their concurrency story is the
    /// merge operator, and adding them here would resurrect the super-node
    /// abort storms the merge path exists to prevent. Detects ABA (write +
    /// revert) via lsm-tree seqno inspection.
    fn check_written_scope(
        &self,
        mut scope: Vec<crate::engine::pending::TreeKey>,
    ) -> Result<(), CommitError> {
        // Validated against the view this transaction read, not against the
        // timestamp it was issued. The two are not the same number: an
        // attempt's timestamp identifies it and orders it, while its view is
        // where its values came from, and it is the view that says which
        // writes it could not have seen. Validating against the higher of the
        // two would silently forgive every write in between. And the view
        // starts below its snapshot when commits were still in flight under
        // it: those land beneath the snapshot after the reads were made.
        let occ_read_ts = self.validate_from.unwrap_or_else(|| self.read_ts.as_raw());
        // Records built on as written at a version the condition check found
        // still in place: nothing wrote them past what this attempt read.
        // Left out of this check only; admission registered them with the
        // rest of the scope, which holds them until the commit applies.
        if !self.accepted_writes.is_empty() {
            scope.retain(|(tree, key)| {
                !self.accepted_writes.iter().any(|accepted| {
                    let (part, accepted_key, ..) = &self.expected_versions[accepted.condition];
                    *part == tree.part && accepted_key == key
                })
            });
        }
        for (tree, key) in &scope {
            let part = &tree.part;
            // Inclusive: a snapshot sees sequence numbers strictly below
            // itself, so a write landing at exactly that number is one this
            // transaction could not have seen. The strict comparison missed
            // precisely the closest concurrent writer, which is the one most
            // likely to be there.
            if self
                .engine
                .written_since_snapshot(*part, key, occ_read_ts)?
            {
                return Err(CommitError::Conflict(format!(
                    "write conflict: key in {part:?} partition was also written by a \
                     transaction that committed after start_ts={occ_read_ts}",
                )));
            }
        }
        Ok(())
    }

    /// The unit of [`Self::seal_unit`] with what goes around it once the
    /// commit has its timestamp, in the order the sealed positions allow. The
    /// operation's binding ([`Self::operation_binding`]) goes after all of it.
    fn seal_stamped_unit(
        &mut self,
        wb: WriteBuffer,
        kept_counts: CountChanges,
        commit_ts: Timestamp,
    ) -> Vec<Mutation> {
        let mut mutations = self.seal_unit(wb, kept_counts);
        // The principal first: the positions the sealed work names count
        // after it, in the unit's body.
        if let Some(actor) = &self.actor {
            mutations.insert(0, Mutation::Actor(actor.clone()));
        }
        // The records keyed by this commit, now that it has its timestamp,
        // after the sealed work whose record sources name earlier positions,
        // in a fixed order.
        let stamp = commit_ts.as_raw().to_be_bytes();
        let mut stamped: Vec<_> = std::mem::take(&mut self.stamped).into_iter().collect();
        stamped.sort_unstable_by(|((a, ak), _), ((b, bk), _)| {
            (a.position(), ak).cmp(&(b.position(), bk))
        });
        for ((part, mut key), value) in stamped {
            key.extend_from_slice(&stamp);
            mutations.push(Mutation::Put {
                partition: partition_to_id(part),
                key,
                value,
            });
        }
        // What the rows mean to the change feed, after them and before the
        // binding. Every unit changing application data carries it, empty or
        // not, so a reader tells a unit sealed under an interpretation from
        // one sealed before there was any.
        if changes_application_data(&mutations)
            || !self.effects.scope_changes.is_empty()
            || !self.effects.dropped.is_empty()
        {
            mutations.push(self.effects.seal());
        } else {
            self.effects = EffectContext::default();
        }
        // The staged catalog changes, after every position the sealed work
        // names: decided with the unit's writes where the entry applies.
        mutations.extend(
            std::mem::take(&mut self.catalog_changes)
                .into_iter()
                .map(Mutation::Command),
        );
        mutations
    }

    /// What binds `attempt` to the client operation this transaction carries
    /// out, if any. It goes last in the unit, after the sealed DERIVED work
    /// whose record sources name positions of the list before it.
    fn operation_binding(&self, attempt: u64) -> Option<Mutation> {
        use coordinode_core::txn::operation::{OperationBinding, OperationCommand};
        self.operation.map(|(op, intent)| {
            Mutation::Operation(OperationCommand::Bind(OperationBinding {
                op,
                intent,
                attempt,
            }))
        })
    }

    /// Fold the document deltas of a node this attempt also writes whole
    /// into that write: a delta staged after the node's record was put (a
    /// node created, then SET, in one statement) is applied to the record,
    /// and one staged before the node is deleted goes with it. One batch then
    /// never carries a put or a delete and a merge for one key, which the
    /// engine refuses, and the record lands as the statement left it.
    fn fold_node_deltas_into_writes(&mut self) -> Result<(), CommitError> {
        use crate::engine::merge::{
            DeltaOperandError, apply_doc_deltas_charged, decode_delta_operands, decode_node_record,
        };
        use coordinode_core::budget::{BatchedWork, QueryBudget, push_charged};
        use coordinode_core::graph::node::NodeRecord;

        if self.merge_node_deltas.is_empty() || self.write_buffer.is_empty() {
            return Ok(());
        }
        let paying = self.write_budget.clone();
        // Made only for a transaction no budget pays for.
        let unlimited;
        let budget = match &paying {
            Some(budget) => budget.as_ref(),
            None => {
                unlimited = QueryBudget::new(u64::MAX);
                &unlimited
            }
        };

        // The nodes that have deltas and are written whole. The deltas of the
        // others stay staged as they are.
        let mut held = budget.empty_charge();
        let mut nodes: Vec<StagedKey> = Vec::new();
        let mut work = BatchedWork::new(budget);
        let mut probe: StagedKey = (Partition::Node, Vec::new());
        for (at, (key, _)) in self.merge_node_deltas.iter().enumerate() {
            work.add(1).map_err(CommitError::Budget)?;
            // A node's deltas follow one another and are looked up once.
            if at > 0 && probe.1 == key {
                continue;
            }
            probe.1.clear();
            probe.1.extend_from_slice(key);
            if self.write_buffer.contains_key(&probe) {
                held.grow(key.len() as u64).map_err(CommitError::Budget)?;
                push_charged(&mut nodes, probe.clone(), &mut held).map_err(CommitError::Budget)?;
            }
        }
        work.finish().map_err(CommitError::Budget)?;

        for key in nodes {
            // Before a record of any size is decoded; the deltas count their
            // own work.
            budget.check().map_err(CommitError::Budget)?;
            // Deleted in this attempt: nothing is left for them to change.
            let Some(Some(bytes)) = self.write_buffer.get_mut(&key) else {
                self.drop_node_deltas(&key.1);
                continue;
            };
            let undecodable = |e: &dyn std::fmt::Display| {
                CommitError::Serialization(format!("node record under a delta: {e}"))
            };
            let bound = NodeRecord::decode_bound(bytes).map_err(|e| undecodable(&e))?;
            let mut held = budget.reserve(bound as u64).map_err(CommitError::Budget)?;
            let mut record = decode_node_record(bytes).map_err(|e| undecodable(&e))?;
            {
                let mut decoded = budget.empty_charge();
                let operands = self.merge_node_deltas.of(&key.1);
                let deltas =
                    decode_delta_operands(operands, &mut decoded).map_err(|e| match e {
                        DeltaOperandError::Budget(stop) => CommitError::Budget(stop),
                        e => CommitError::Serialization(format!("node document delta: {e}")),
                    })?;
                apply_doc_deltas_charged(&mut record, &deltas, &mut held)
                    .map_err(CommitError::Budget)?;
            }
            // Beside the bytes it replaces, until they are freed.
            let unencodable = |e| CommitError::Serialization(format!("node record: {e}"));
            let sorting = budget
                .reserve(record.sorting_bytes() as u64)
                .map_err(CommitError::Budget)?;
            let len = record.encoded_len().map_err(unencodable)?;
            let staged = budget.reserve(len as u64).map_err(CommitError::Budget)?;
            let value = record.to_msgpack_sized(len).map_err(unencodable)?;
            drop(sorting);
            staged.keep_until_query_ends();
            let old = std::mem::replace(bytes, value);
            let freed = old.capacity();
            drop(old);
            let own = self
                .earlier
                .as_ref()
                .is_none_or(|earlier| earlier.rewritten.holds(Staged::Write, key.0, &key.1));
            if own && let Some(paying) = &paying {
                paying.give_back_kept(freed as u64);
            }
            // In the record now.
            self.drop_node_deltas(&key.1);
        }
        Ok(())
    }

    /// Bind the store's history domain before this commit makes history
    /// visible, unless it is bound: the domain is the store's deployment, and
    /// a store that has none yet founds it here, in a unit of its own ordered
    /// before this commit through the same path, the way every founder does.
    ///
    /// Founding is a metadata command decided where it applies: the first
    /// recorded candidate stands, and this commit reads back the one that did,
    /// so a losing candidate is named nowhere. An enrolled member proposes the
    /// deployment it was enrolled in. The unit waits as this commit's write
    /// concern asks, and comes first in the log, so the binding is never less
    /// durable than the history it binds. Once bound, a commit pays one read.
    ///
    /// # Errors
    ///
    /// The binding is ambiguous ([`StorageError::DeploymentConflict`]), the
    /// founding unit fails, or a waited-for founding left no binding.
    fn found_history_domain(
        &self,
        oracle: &TimestampOracle,
        ctx: &CommitContext<'_>,
    ) -> Result<(), CommitError> {
        use crate::engine::metadata::{bound_deployment, founding_candidate};
        use coordinode_core::txn::proposal::MetadataCommand;
        if bound_deployment(self.engine)?.is_some() {
            return Ok(());
        }
        let mutations = vec![Mutation::Command(MetadataCommand::RecordDeployment {
            id: founding_candidate(self.engine)?,
        })];
        if let Some(stop) = self.write_budget.as_deref() {
            stop.check().map_err(CommitError::Budget)?;
        }
        // Held as not yet logged until the unit is handed over, so no closed
        // bound passes over it.
        let (ts, held) = self
            .engine
            .pending_commits()
            .obligate(|| oracle.next().as_raw());
        if let (Some(pipeline), Some(id_gen)) = (ctx.pipeline, ctx.id_gen) {
            let proposal = RaftProposal {
                id: id_gen.next(),
                mutations,
                commit_ts: Timestamp::from_raw(ts),
                start_ts: Timestamp::ZERO,
                bypass_rate_limiter: true,
            };
            // Refused in another term as this commit would be.
            held.seal_in_term(proposal.id, self.opened_in);
            pipeline
                .propose_with_concern(&proposal, ctx.write_concern)
                .map_err(proposal_err_to_commit)?;
        } else if self.engine.has_journal() {
            self.engine
                .commit_logged(&mutations, ts, ctx.write_concern.journal)?;
        } else {
            let _admitted = self.engine.admit_write(&mutations)?;
            self.engine.apply_proposal_at(&mutations, ts)?;
        }
        // A unit not waited for may land after this read; it still comes
        // before this commit in the log.
        if !ctx.write_concern.w.is_fire_and_forget() && bound_deployment(self.engine)?.is_none() {
            return Err(CommitError::Serialization(
                "the history domain was founded but no binding was recorded".into(),
            ));
        }
        Ok(())
    }

    /// The unit this attempt commits, from its drained write buffer `wb`, the
    /// changes `kept_counts` to the kept counts and its merge buffers: point writes (a DERIVED index's entries left out),
    /// merge operands in their staged order, dense delete runs coalesced into
    /// range deletes, and last the sealed DERIVED work, whose record sources
    /// name positions of this final list.
    fn seal_unit(&mut self, wb: WriteBuffer, kept_counts: CountChanges) -> Vec<Mutation> {
        let derived = std::mem::take(&mut self.derived);
        debug_assert!(
            self.range_removals.iter().all(|(rp, start, end)| {
                !wb.keys().any(|(p, k)| {
                    p == rp && k.as_slice() >= start.as_slice() && k.as_slice() < end.as_slice()
                })
            }),
            "an attempt writes inside a range it removes"
        );
        // Adj merge operands: bypass MVCC, raw keys, staged order kept.
        let staged = std::mem::take(&mut self.merge_adj_ops);
        let adjacency = encode_staged_adj(&staged);
        // Room for the whole unit at once, what is added once it has its
        // timestamp included: grown by doubling, the list would lie in memory
        // twice while it moves.
        const PRINCIPAL_NAMESPACE_EFFECTS_BINDING: usize = 4;
        let mut mutations: Vec<Mutation> = Vec::with_capacity(
            self.range_removals.len()
                + wb.len()
                + adjacency.len()
                + self.merge_node_deltas.len()
                + self.merge_counter_deltas.len()
                + kept_counts.len()
                + derived.len()
                + self.stamped.len()
                + self.catalog_changes.len()
                + PRINCIPAL_NAMESPACE_EFFECTS_BINDING,
        );
        mutations.extend(std::mem::take(&mut self.range_removals).into_iter().map(
            |(part, start, end)| Mutation::RemoveRange {
                partition: partition_to_id(part),
                start,
                end,
            },
        ));
        let genuine_ranges = mutations.len();
        mutations.extend(
            wb.into_iter()
                .filter(|((part, key), _)| !(*part == Partition::Idx && derived.owns(key)))
                .map(|((part, key), value)| match value {
                    Some(v) => Mutation::Put {
                        partition: partition_to_id(part),
                        key,
                        value: v,
                    },
                    None => Mutation::Delete {
                        partition: partition_to_id(part),
                        key,
                    },
                }),
        );

        for (key, operand) in adjacency {
            mutations.push(Mutation::Merge {
                partition: PartitionId::Adj,
                key: key.to_vec(),
                operand,
            });
        }
        for (key, operand) in self.merge_node_deltas.take() {
            mutations.push(Mutation::Merge {
                partition: PartitionId::Node,
                key,
                operand,
            });
        }
        for (key, delta) in self
            .merge_counter_deltas
            .drain()
            .chain(kept_counts)
            .filter(|(_, d)| *d != 0)
        {
            mutations.push(Mutation::Merge {
                partition: PartitionId::Counter,
                key,
                operand: encode_counter_delta(delta),
            });
        }

        // Coalesce dense runs of point deletes into range deletes before
        // proposing: a bulk delete ("delete all relationships between these
        // nodes", DROP) replicates + PITR-logs as a few range ops instead of N
        // point tombstones. Non-deletes / short runs untouched.
        let mut mutations = coordinode_core::txn::coalesce::coalesce_delete_mutations(
            mutations,
            coordinode_core::txn::coalesce::DEFAULT_MIN_RUN,
        );
        // The ranges coalescing made stand for point deletes, each of a key
        // the change feed names. The removals of whole ranges come first and
        // pass through as they are, so every later range is a run. Every
        // operation here is a row change, so its position is its row
        // position.
        self.effects.runs = mutations
            .iter()
            .enumerate()
            .skip(genuine_ranges)
            .filter(|(_, m)| matches!(m, Mutation::RemoveRange { .. }))
            // A unit past u32 positions exceeds every frame bound and is
            // refused before the log.
            .filter_map(|(at, _)| u32::try_from(at).ok())
            .collect();
        // Past every position counted above.
        #[cfg(feature = "columnar")]
        mutations.extend(self.tables.take_rows());
        // The unit names the namespace its rows belong to before them; the
        // positions DERIVED work names count it, so it goes in first.
        mutations.insert(0, Mutation::Namespace(self.engine.namespace()));
        if !derived.is_empty() {
            derived.seal(&mut mutations);
        }
        mutations
    }

    /// Move the engine's schema generation if this attempt changed a
    /// definition and its writes landed. Called on the paths that applied
    /// them, never on one that returned early.
    fn publish_schema_change(&mut self) {
        if std::mem::take(&mut self.schema_changed) {
            self.engine.note_schema_change();
        }
    }

    /// MVCC-aware prefix scan: snapshot results overlaid with buffered writes
    /// in key order, the same view [`Self::get`] gives one key at a time: a
    /// buffered value replaces the storage row for its key, and a buffered
    /// tombstone removes it. Legacy mode scans the engine directly and
    /// overlays the (empty-in-legacy) buffer.
    pub fn prefix_scan(&self, part: Partition, prefix: &[u8]) -> StorageResult<Vec<KvPair>> {
        // Own writes under the prefix, values and tombstones, in key order:
        // readers group consecutive keys (a node's versions).
        let buffer_matches: Vec<(Vec<u8>, Option<Vec<u8>>)> = self
            .buffered_with_prefix(part, prefix)
            .map(|(k, v)| (k.to_vec(), v.map(<[u8]>::to_vec)))
            .collect();

        let stored: Vec<KvPair> = match self.snapshot {
            // Scanned keys are not conflict-tracked: see `get` — the default
            // level validates writes only, and FOR UPDATE is the opt-in that
            // pins scanned rows into the scope.
            Some(snap) => self
                .engine
                .snapshot_prefix_scan(&snap, part, prefix)?
                .into_iter()
                .map(|(k, v)| (k, v.to_vec()))
                .collect(),
            None => {
                // Legacy mode: writes apply straight to the engine, so the
                // buffer is empty and `buffer_matches` overlays nothing.
                let mut rows = Vec::new();
                for guard in self.engine.prefix_scan(part, prefix)? {
                    let (k, v) = guard.into_inner()?;
                    rows.push((k.to_vec(), v.to_vec()));
                }
                rows
            }
        };
        Ok(merge_overlay(stored, buffer_matches))
    }

    /// The rows [`Self::prefix_scan`] returns, handed to `visit` one at a time
    /// in key order instead of collected: the caller keeps, and pays for, only
    /// what it retains.
    ///
    /// Each row counts one unit of `budget`'s work (which checks its deadline
    /// and cancellation) and holds its bytes against the budget while `visit`
    /// sees it; this transaction's own writes under the prefix are read in
    /// place, in order, with nothing copied. A refusal stops the scan before
    /// the row it was for is read further.
    ///
    /// # Errors
    ///
    /// A storage failure, the budget's refusal, or the first error of `visit`.
    pub fn prefix_for_each<E>(
        &self,
        part: Partition,
        prefix: &[u8],
        budget: &coordinode_core::budget::QueryBudget,
        mut visit: impl FnMut(&[u8], &[u8]) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<StorageError> + From<coordinode_core::budget::BudgetStop>,
    {
        // Own writes under the prefix, by reference and in key order as the
        // buffer keeps them, so the stored rows they shadow are skipped as
        // they stream past; nothing is copied.
        let mut overlay = self.buffered_with_prefix(part, prefix).peekable();

        let mut emit = |key: &[u8], value: &[u8]| -> Result<(), E> {
            budget.work(1)?;
            let _row = budget.reserve(row_bytes(key, value))?;
            visit(key, value)
        };
        let mut stored_row = |key: &[u8], value: &[u8]| -> Result<(), E> {
            // Own writes before this key come first, in order.
            while let Some((own_key, own_value)) = overlay.next_if(|(k, _)| *k < key) {
                if let Some(own_value) = own_value {
                    emit(own_key, own_value)?;
                }
            }
            // An own write of the same key replaces this row, or removes it.
            if let Some((own_key, own_value)) = overlay.next_if(|(k, _)| *k == key) {
                return match own_value {
                    Some(own_value) => emit(own_key, own_value),
                    None => budget.work(1).map_err(E::from),
                };
            }
            emit(key, value)
        };
        match self.snapshot {
            Some(snap) => {
                for guard in self.engine.snapshot_prefix_iter(&snap, part, prefix)? {
                    let (key, value) = guard.into_inner().map_err(StorageError::from)?;
                    stored_row(&key, &value)?;
                }
            }
            None => {
                for guard in self.engine.prefix_scan(part, prefix)? {
                    let (key, value) = guard.into_inner().map_err(StorageError::from)?;
                    stored_row(&key, &value)?;
                }
            }
        }
        for (own_key, own_value) in overlay {
            if let Some(own_value) = own_value {
                emit(own_key, own_value)?;
            }
        }
        Ok(())
    }

    /// The rows of `part` under `prefix` at this transaction's snapshot, as
    /// an iterator the caller owns and can keep past this borrow, so a long
    /// read can go on from where it stopped on another thread. `None` when
    /// the transaction holds its own writes under the prefix (their overlay
    /// is read through [`Self::prefix_for_each`]) or reads without a
    /// snapshot. The caller counts each row it takes to its budget, as
    /// [`Self::prefix_for_each`] does.
    ///
    /// # Errors
    ///
    /// The snapshot is no longer retained, or the scan cannot start.
    pub fn owned_prefix_iter(
        &self,
        part: Partition,
        prefix: &[u8],
    ) -> StorageResult<Option<crate::engine::StorageIter>> {
        if self.buffered_with_prefix(part, prefix).next().is_some() {
            return Ok(None);
        }
        let Some(snap) = self.snapshot else {
            return Ok(None);
        };
        self.engine
            .snapshot_prefix_iter(&snap, part, prefix)
            .map(Some)
    }

    /// [`Self::prefix_for_each`] over every partition of `parts` at once:
    /// their rows under `prefix`, as this transaction sees them, handed to
    /// `visit` in one key order. For a key family split over partitions
    /// whose readers group consecutive keys (a node's own record and the
    /// versions of a temporal node).
    ///
    /// # Errors
    ///
    /// A storage failure, the budget's refusal, or the first error of `visit`.
    pub fn prefix_for_each_merged<E>(
        &self,
        parts: &[Partition],
        prefix: &[u8],
        budget: &coordinode_core::budget::QueryBudget,
        mut visit: impl FnMut(&[u8], &[u8]) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<StorageError> + From<coordinode_core::budget::BudgetStop>,
    {
        self.prefix_for_each_record(
            parts,
            prefix,
            |units| budget.work(units),
            |key, value, ()| {
                let _row = budget.reserve(row_bytes(key, value))?;
                visit(key, value)
            },
        )
    }

    /// [`Self::prefix_for_each_merged`] for a reader that charges the rows
    /// itself: nothing is reserved for a row, so `visit` pays for its bytes
    /// first, from memory it reserved for many. `work` is told of each row
    /// read, and stops the scan with what it fails with. `visit` also gets
    /// what `S` keeps of each row's revision, taken from the row read; a row
    /// this transaction wrote has none yet
    /// ([`crate::engine::UNKNOWN_REVISION`]).
    ///
    /// # Errors
    ///
    /// A storage failure, or the first error of `work` or `visit`.
    pub fn prefix_for_each_record<S: KeepRevision, E>(
        &self,
        parts: &[Partition],
        prefix: &[u8],
        mut work: impl FnMut(u64) -> Result<(), coordinode_core::budget::BudgetStop>,
        mut visit: impl FnMut(&[u8], &[u8], S) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<StorageError> + From<coordinode_core::budget::BudgetStop>,
    {
        let mut sources = Vec::with_capacity(parts.len());
        for &part in parts {
            let stored = match self.snapshot {
                Some(snap) => self.engine.snapshot_prefix_iter(&snap, part, prefix)?,
                None => self.engine.prefix_scan(part, prefix)?,
            };
            let own: OwnWrites<'_> = Box::new(self.buffered_with_prefix(part, prefix));
            sources.push(MergeSource {
                stored,
                pending: None,
                own: own.peekable(),
                head: None,
            });
        }
        loop {
            let mut next: Option<usize> = None;
            for at in 0..sources.len() {
                if sources[at].head.is_none() {
                    sources[at].head = sources[at].advance(&mut work)?;
                }
                let Some(row) = &sources[at].head else {
                    continue;
                };
                if next.is_none_or(|n| {
                    sources[n]
                        .head
                        .as_ref()
                        .is_some_and(|best| row.key() < best.key())
                }) {
                    next = Some(at);
                }
            }
            let Some(at) = next else {
                return Ok(());
            };
            let Some(row) = sources[at].head.take() else {
                return Ok(());
            };
            work(1)?;
            let revision = S::keep(|| self.told_revision(row.revision()));
            visit(row.key(), row.value(), revision)?;
        }
    }

    /// The rows of `part` with keys in `[start, end)`, in key order, as this
    /// transaction sees them (its snapshot overlaid with its own writes,
    /// which [`Self::prefix_for_each`] gives for a prefix), handed to `visit`
    /// until it breaks. Each row counts one unit of `budget`'s work and holds
    /// its bytes while `visit` sees it. Starting at an arbitrary key, a
    /// caller resumes a long range page by page without reading what it has
    /// passed.
    ///
    /// # Errors
    ///
    /// A storage failure, the budget's refusal, or the first error of `visit`.
    pub fn range_for_each<E>(
        &self,
        part: Partition,
        start: &[u8],
        end: &[u8],
        budget: &coordinode_core::budget::QueryBudget,
        mut visit: impl FnMut(&[u8], &[u8]) -> Result<core::ops::ControlFlow<()>, E>,
    ) -> Result<(), E>
    where
        E: From<StorageError> + From<coordinode_core::budget::BudgetStop>,
    {
        use core::ops::ControlFlow;
        if start >= end {
            return Ok(());
        }
        // Own writes in the range, by reference and in key order as the
        // buffer keeps them; nothing is copied.
        let mut overlay = self.buffered_in_range(part, start, end).peekable();

        let mut emit = |key: &[u8], value: &[u8]| -> Result<ControlFlow<()>, E> {
            budget.work(1)?;
            let _row = budget.reserve(row_bytes(key, value))?;
            visit(key, value)
        };
        // The engine's range bound is inclusive; `end` is not.
        for guard in self.base_range_seekable(part, start, end)? {
            let (key, value) = guard.into_inner().map_err(StorageError::from)?;
            if key.as_ref() >= end {
                break;
            }
            // Own writes before this key come first, in order.
            while let Some((own_key, own_value)) = overlay.next_if(|(k, _)| *k < key.as_ref()) {
                if let Some(own_value) = own_value
                    && emit(own_key, own_value)?.is_break()
                {
                    return Ok(());
                }
            }
            // An own write of the same key replaces this row, or removes it.
            let flow = match overlay.next_if(|(k, _)| *k == key.as_ref()) {
                Some((own_key, Some(own_value))) => emit(own_key, own_value)?,
                Some((_, None)) => {
                    budget.work(1)?;
                    ControlFlow::Continue(())
                }
                None => emit(&key, &value)?,
            };
            if flow.is_break() {
                return Ok(());
            }
        }
        for (own_key, own_value) in overlay {
            if let Some(own_value) = own_value
                && emit(own_key, own_value)?.is_break()
            {
                return Ok(());
            }
        }
        Ok(())
    }

    /// Keyset-resumed page of a prefix scan over `parts`, reading the
    /// transaction's pinned snapshot. Returns up to `limit` rows whose key
    /// carries `prefix`, those of every partition in one key order, starting
    /// strictly after `start_after` (or at the prefix start when `None`), plus
    /// the last key returned (the next page's resume point) and whether the
    /// prefix is exhausted. Each returned key is OCC-tracked.
    ///
    /// This is the cursor's memory-bounded source: it holds at most one page
    /// regardless of the prefix's total size. It reads the committed snapshot
    /// only and does NOT overlay this transaction's own buffered writes — the
    /// keyset cursor falls back to a materialised scan when the transaction has
    /// buffered writes over the prefix.
    pub fn prefix_scan_paged(
        &mut self,
        parts: &[Partition],
        prefix: &[u8],
        start_after: Option<&[u8]>,
        limit: usize,
    ) -> StorageResult<PagedScan> {
        self.prefix_scan_paged_records(parts, prefix, start_after, limit)
    }

    /// [`Self::prefix_scan_paged`] whose rows also hold what `S` keeps of
    /// their revisions.
    ///
    /// # Errors
    ///
    /// A storage failure.
    pub fn prefix_scan_paged_records<S: KeepRevision>(
        &mut self,
        parts: &[Partition],
        prefix: &[u8],
        start_after: Option<&[u8]>,
        limit: usize,
    ) -> StorageResult<PagedScan<S>> {
        let start = match start_after {
            Some(after) => {
                // The smallest key strictly greater than `after`.
                let mut s = after.to_vec();
                s.push(0);
                s
            }
            None => prefix.to_vec(),
        };
        let end = prefix_upper_bound(prefix);
        // Paged rows are not conflict-tracked by default. This is the exact
        // case the FOR UPDATE design exists for: a long cursor pinning every
        // observed page into the conflict set would make large read-mostly
        // transactions unable to commit next to any writer. FOR UPDATE opts
        // the rows the caller will update back in, via `ensure_occ_scope`.
        let within = |key: &[u8]| key.starts_with(prefix);
        self.page_of(parts, (&start, &end), within, limit, None)
    }

    /// [`Self::prefix_scan_paged`] holding the page within a budget: every
    /// growth of the page's row list, every row copied into it and the
    /// cursor copied out of it are paid by `held` before the memory is
    /// taken; the caller keeps `held` for as long as it keeps the page. A
    /// row that does not fit stops the read with the budget's refusal before
    /// it is copied.
    ///
    /// # Errors
    ///
    /// A storage failure, or the budget's refusal ([`StorageError::Budget`]).
    pub fn prefix_scan_paged_charged<S: KeepRevision>(
        &mut self,
        parts: &[Partition],
        prefix: &[u8],
        start_after: Option<&[u8]>,
        limit: usize,
        held: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StorageResult<PagedScan<S>> {
        // Bytes of `n` bytes' worth of memory about to exist: fits in u64.
        let mut charge = |n: usize| held.grow(n as u64);
        let start = match start_after {
            Some(after) => {
                charge(after.len() + 1)?;
                // The smallest key strictly greater than `after`.
                let mut s = Vec::with_capacity(after.len() + 1);
                s.extend_from_slice(after);
                s.push(0);
                s
            }
            None => {
                charge(prefix.len())?;
                prefix.to_vec()
            }
        };
        let end = prefix_upper_bound(prefix);
        let within = |key: &[u8]| key.starts_with(prefix);
        self.page_of(parts, (&start, &end), within, limit, Some(held))
    }

    /// The first `limit` rows of the committed snapshot over `parts` with keys
    /// from `start` on, as long as they are `within` the scan, in one key
    /// order. A row is copied once, into the page, wherever it came from: a
    /// key family split over partitions has no key in two of them. `held`,
    /// when given, pays for the page before it is taken.
    fn page_of<S: KeepRevision>(
        &self,
        parts: &[Partition],
        (start, end): (&[u8], &[u8]),
        within: impl Fn(&[u8]) -> bool,
        limit: usize,
        mut held: Option<&mut coordinode_core::budget::MemoryCharge<'_>>,
    ) -> StorageResult<PagedScan<S>> {
        let row = core::mem::size_of::<(Vec<u8>, S::Paged)>();
        /// Pay for `n` bytes of memory about to exist: fits in u64.
        fn charge(
            held: &mut Option<&mut coordinode_core::budget::MemoryCharge<'_>>,
            n: usize,
        ) -> Result<(), coordinode_core::budget::BudgetStop> {
            held.as_mut().map_or(Ok(()), |held| held.grow(n as u64))
        }
        let mut sources = Vec::with_capacity(parts.len());
        for &part in parts {
            let rows = self.base_range_seekable(part, start, end)?;
            sources.push(PageSource::new(rows, &within)?);
        }
        let mut rows: Vec<(Vec<u8>, S::Paged)> = Vec::new();
        let mut exhausted = true;
        while let Some(source) = sources
            .iter_mut()
            .filter(|source| source.head.is_some())
            .min_by(|a, b| a.head_key().cmp(&b.head_key()))
        {
            if rows.len() == limit {
                // At least one more matching row exists beyond this page.
                exhausted = false;
                break;
            }
            let Some((key, value)) = source.head.take() else {
                break;
            };
            if rows.len() == rows.capacity() {
                // The list grows by as many slots as it holds, at least four,
                // never past the page. The new one is paid for whole: the old
                // one is there until the rows have moved.
                let room = rows.capacity();
                let more = room.max(4).min(limit - room);
                charge(&mut held, (room + more) * row)?;
                rows.reserve_exact(more);
                if let Some(held) = &mut held {
                    held.shrink((room * row) as u64);
                }
            }
            charge(&mut held, key.len() + value.len())?;
            let revision = S::keep(|| self.told_revision(value.revision()));
            rows.push((key.to_vec(), revision.page(&value)));
            source.advance(&within)?;
        }
        let last_key = match rows.last() {
            Some((k, _)) => {
                charge(&mut held, k.len())?;
                Some(k.clone())
            }
            None => None,
        };
        Ok(PagedScan {
            rows,
            last_key,
            exhausted,
        })
    }

    /// At most `limit` rows of `parts` with keys in `[start, end)`, in key
    /// order, strictly after `start_after` when given, with the same paging,
    /// snapshot and tracking contract as [`Self::prefix_scan_paged`]: an
    /// ordered index read for the entries below a bound, which a prefix
    /// cannot express.
    pub fn range_scan_paged(
        &mut self,
        parts: &[Partition],
        start: &[u8],
        end: &[u8],
        start_after: Option<&[u8]>,
        limit: usize,
    ) -> StorageResult<PagedScan> {
        let from = match start_after {
            Some(after) if after >= start => {
                let mut s = after.to_vec();
                s.push(0);
                s
            }
            _ => start.to_vec(),
        };
        if from.as_slice() >= end {
            return Ok(PagedScan {
                rows: Vec::new(),
                last_key: None,
                exhausted: true,
            });
        }
        // The engine's range bound is inclusive; `end` is not.
        let within = |key: &[u8]| key < end;
        self.page_of(parts, (&from, end), within, limit, None)
    }
}

/// The rows of one partition a page is read from, the next of them held
/// where the engine keeps it while those of the others are compared.
struct PageSource {
    rows: crate::engine::SeekableStorageIter,
    head: Option<(lsm_tree::UserKey, crate::engine::Payload)>,
}

impl PageSource {
    fn new(
        rows: crate::engine::SeekableStorageIter,
        within: &impl Fn(&[u8]) -> bool,
    ) -> StorageResult<Self> {
        let mut source = Self { rows, head: None };
        source.advance(within)?;
        Ok(source)
    }

    /// Stand at the next row, at none past the last one `within` the scan.
    fn advance(&mut self, within: &impl Fn(&[u8]) -> bool) -> StorageResult<()> {
        self.head = match self.rows.next() {
            Some(row) => Some(row.into_inner()?).filter(|(key, _)| within(key)),
            None => None,
        };
        Ok(())
    }

    fn head_key(&self) -> Option<&[u8]> {
        self.head.as_ref().map(|(key, _)| key.as_ref())
    }
}

/// One row of a [`MergeSource`]: as stored, or this transaction's own.
enum MergeRow<'s> {
    Stored(lsm_tree::UserKey, crate::engine::Payload),
    Own(&'s [u8], &'s [u8]),
}

impl MergeRow<'_> {
    fn key(&self) -> &[u8] {
        match self {
            Self::Stored(key, _) => key,
            Self::Own(key, _) => key,
        }
    }

    fn value(&self) -> &[u8] {
        match self {
            Self::Stored(_, value) => value,
            Self::Own(_, value) => value,
        }
    }

    /// The timestamp of the commit that wrote the row.
    fn revision(&self) -> u64 {
        match self {
            Self::Stored(_, value) => value.revision(),
            Self::Own(..) => crate::engine::UNKNOWN_REVISION,
        }
    }
}

/// A transaction's own writes under a prefix: each key with its value, or
/// `None` for a removal.
type OwnWrites<'s> = Box<dyn Iterator<Item = (&'s [u8], Option<&'s [u8]>)> + 's>;

/// One partition's rows under a prefix in
/// [`Transaction::prefix_for_each_merged`]: its stored rows overlaid with the
/// transaction's own writes, the next row held while the others are compared.
struct MergeSource<'s> {
    stored: crate::engine::StorageIter,
    /// The stored row read and not yet handed on.
    pending: Option<(lsm_tree::UserKey, crate::engine::Payload)>,
    own: core::iter::Peekable<OwnWrites<'s>>,
    head: Option<MergeRow<'s>>,
}

impl<'s> MergeSource<'s> {
    /// The partition's next row as the transaction sees it: an own write
    /// replaces the stored row of its key, and an own removal hides it.
    fn advance(
        &mut self,
        work: &mut impl FnMut(u64) -> Result<(), coordinode_core::budget::BudgetStop>,
    ) -> StorageResult<Option<MergeRow<'s>>> {
        let Self {
            stored,
            pending,
            own,
            ..
        } = self;
        loop {
            if pending.is_none() {
                *pending = match stored.next() {
                    Some(guard) => Some(guard.into_inner()?),
                    None => None,
                };
            }
            let Some((key, _)) = pending.as_ref() else {
                // Only own writes are left.
                for (own_key, own_value) in own.by_ref() {
                    match own_value {
                        Some(own_value) => return Ok(Some(MergeRow::Own(own_key, own_value))),
                        None => work(1)?,
                    }
                }
                return Ok(None);
            };
            let key: &[u8] = key;
            // Own writes before the stored row come first; one of the same
            // key replaces it, or removes it.
            let own_row = match own.next_if(|(k, _)| *k < key) {
                Some(row) => Some(row),
                None => {
                    let same = own.next_if(|(k, _)| *k == key);
                    if same.is_some() {
                        *pending = None;
                    }
                    same
                }
            };
            match own_row {
                Some((own_key, Some(own_value))) => {
                    return Ok(Some(MergeRow::Own(own_key, own_value)));
                }
                Some((_, None)) => work(1)?,
                None => {
                    let Some((key, value)) = pending.take() else {
                        continue;
                    };
                    return Ok(Some(MergeRow::Stored(key, value)));
                }
            }
        }
    }
}

/// One page of a keyset-resumed prefix scan (see
/// [`Transaction::prefix_scan_paged`]), its rows holding what `S` keeps of
/// their revisions.
pub struct PagedScan<S: KeepRevision = ()> {
    /// The page's rows, in key order.
    pub rows: Vec<(Vec<u8>, S::Paged)>,
    /// Storage key of the last row returned: the resume point for the next page.
    /// `None` when the page is empty.
    pub last_key: Option<Vec<u8>>,
    /// True when the prefix has no rows beyond this page.
    pub exhausted: bool,
}

/// Whether `claim` is decided before its commit takes a timestamp rather
/// than after.
///
/// A unique value held by a stored node a build has not reached is found by
/// reading those nodes, which can take long. It need not wait for the
/// timestamp: a node that takes the value after the read writes the value's
/// entry key, as the claimant does, and one of the two commits is refused
/// there; a writer older than the index is refused by the schema revision
/// the index was published with.
fn decided_before_admission(claim: &coordinode_core::txn::invariant::Claim) -> bool {
    matches!(
        claim.predicate,
        coordinode_core::txn::invariant::ClaimPredicate::UniqueHolder {
            uncovered: Some(_),
            ..
        }
    )
}

/// The smallest key that sorts strictly after every key carrying `prefix`, for
/// use as an inclusive range upper bound (callers still filter with
/// `starts_with`, since the bound itself may be a real, non-matching key).
fn prefix_upper_bound(prefix: &[u8]) -> Vec<u8> {
    let mut end = prefix.to_vec();
    while let Some(last) = end.pop() {
        if last < 0xFF {
            end.push(last + 1);
            return end;
        }
    }
    // Empty or all-0xFF prefix: extend with 0xFF to cover the rest of the
    // keyspace (node-scan prefixes never reach this branch).
    let mut end = prefix.to_vec();
    end.push(0xFF);
    end
}

/// Bytes a row holds while a budgeted scan hands it on: its key and value.
fn row_bytes(key: &[u8], value: &[u8]) -> u64 {
    // Both are slices of memory that exists, so their sum fits in u64.
    (key.len() + value.len()) as u64
}

/// `stored` rows overlaid with `overlay` rows, both in key order, into one
/// list in key order: an overlay row replaces the stored row of its key.
fn merge_overlay(stored: Vec<KvPair>, overlay: Vec<(Vec<u8>, Option<Vec<u8>>)>) -> Vec<KvPair> {
    if overlay.is_empty() {
        return stored;
    }
    let mut out = Vec::with_capacity(stored.len() + overlay.len());
    let mut stored = stored.into_iter().peekable();
    for (key, value) in overlay {
        while let Some(next) = stored.next_if(|(k, _)| *k < key) {
            out.push(next);
        }
        // The stored row of the same key, if any, is shadowed: replaced by
        // the buffered value, or removed by the buffered tombstone.
        stored.next_if(|(k, _)| *k == key);
        if let Some(value) = value {
            out.push((key, value));
        }
    }
    out.extend(stored);
    out
}

mod derived;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod replaced_write_tests;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod write_payment_tests;

pub(crate) mod tree_room;
use tree_room::TreeRoom;

mod written_at;
use written_at::{written_at, written_from};

#[cfg(test)]
#[allow(clippy::expect_used)]
mod effects_tests;

#[cfg(test)]
#[allow(clippy::expect_used)]
mod size_tests;
