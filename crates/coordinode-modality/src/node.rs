//! Node store — typed read/write of [`NodeRecord`] in
//! [`Partition::Node`], with first-class support for both
//! non-temporal labels (one row per node id) and
//! temporal labels (one row per `valid_from` version).
//!
//! The store hides:
//!
//! - Key format selection between the 16-byte non-temporal key
//!   (`node:<shard><id>`) and the 25-byte temporal key
//!   (`node:<shard><id>:<valid_from>`).
//! - MessagePack encode / decode at the (de)serialization boundary.
//! - Shard-scoped scans (prefix walks over a known shard).
//! - Per-id temporal version walks (prefix walks over a known id).
//!
//! ## Transaction threading
//!
//! Every method takes an explicit `&mut Transaction` (writes) or
//! `&Transaction` (reads). Writes buffer on the transaction and apply
//! at [`Transaction::commit`]; reads go through the transaction's
//! read path (`read_untracked` for points, `base_prefix_scan` /
//! `base_prefix_iter` for prefix walks, `snapshot_get_at` for pinned
//! visibility probes).
//!
//! ## Temporal semantics
//!
//! Temporal labels store one row per version. The "current as-of T"
//! read scans the per-id prefix and picks the row whose
//! `valid_from <= T` is largest. The store exposes this directly via
//! [`NodeStore::get_at`] so callers don't reimplement the seek-and-pick.

use coordinode_core::graph::node::{
    NodeId, NodeRecord, VersionBounds, decode_node_key, decode_temporal_node_key, encode_node_key,
    encode_temporal_node_key, temporal_node_id_prefix,
};
use coordinode_core::index::derive::EntryOwner;
use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::scope::TreeId;
use coordinode_storage::engine::transaction::{PagedScan, Transaction};
use coordinode_storage::engine::{KeepRevision, StorageIter, UNKNOWN_REVISION};

use crate::error::{StoreError, StoreResult};
use coordinode_core::graph::node_history::{HistoryLayout, is_node_copy};

pub mod copy;
mod history;
pub mod timeline;

/// Visitor for [`NodeStore::for_each_in_shard_at_snapshot`]: receives each
/// node's id, raw storage key, and decoded record, returning
/// [`ControlFlow::Break`](core::ops::ControlFlow::Break) to stop the walk early.
pub type ShardVisitor<'a> =
    dyn FnMut(NodeId, &[u8], &NodeRecord) -> StoreResult<core::ops::ControlFlow<()>> + 'a;

/// Visitor for [`NodeStore::for_each_row_in_shard`]: receives each raw node
/// row as `(key, value)`, returning
/// [`ControlFlow::Break`](core::ops::ControlFlow::Break) to stop the walk early.
pub type RowVisitor<'a> = dyn FnMut(&[u8], &[u8]) -> StoreResult<core::ops::ControlFlow<()>> + 'a;

/// The state written to a version of a temporal node: its record and the
/// valid time it states besides its start, which the node's history keeps
/// with the state.
#[derive(Clone, Copy, Debug)]
pub struct VersionState<'r> {
    /// The version's record.
    pub record: &'r NodeRecord,
    /// The valid time the record states besides its start.
    pub bounds: VersionBounds,
}

impl<'r> VersionState<'r> {
    /// The state of `record` with `bounds`.
    #[must_use]
    pub const fn new(record: &'r NodeRecord, bounds: VersionBounds) -> Self {
        Self { record, bounds }
    }
}

/// Layer 4 node store. Reads/writes [`NodeRecord`] via shard-aware
/// keys over a [`Transaction`]; supports temporal and non-temporal
/// flavours.
pub trait NodeStore {
    /// Read a non-temporal node record by (shard, id). Returns `None`
    /// if the key is absent or has been tombstoned. Untracked — does not
    /// join the OCC read-set (cheap read path for bulk / background work).
    fn get(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
    ) -> StoreResult<Option<NodeRecord>>;

    /// Batch counterpart of [`Self::get`]: read many node records by id in one
    /// call, returning a record (or `None`) per input id in the same order.
    /// Resolves all keys through a single batched engine `multi_get` (one
    /// version-snapshot acquisition + batched bloom/SST traversal) instead of a
    /// per-id lookup loop. Untracked, same as [`Self::get`]. Use it to
    /// materialize the node records behind an index or vector-search result set.
    fn get_many(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_ids: &[NodeId],
    ) -> StoreResult<Vec<Option<NodeRecord>>>;

    /// [`Self::get_many`] holding the records within `budget`: the list of
    /// results is charged before it is made, and each record, read where the
    /// store holds it and never copied raw, is charged its decode's bound
    /// before it is decoded, then what it holds. A record that does not fit
    /// stops the read with the budget's refusal before it is decoded, and
    /// every charge taken so far goes back. The returned charge pays for the
    /// list and the records for as long as the caller holds them; a record
    /// moved elsewhere takes its share along with
    /// [`coordinode_core::budget::MemoryCharge::transfer`].
    ///
    /// # Errors
    ///
    /// As [`Self::get_many`], or the budget's refusal
    /// ([`StoreError::Budget`]).
    fn get_many_charged<'b>(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_ids: &[NodeId],
        budget: &'b coordinode_core::budget::QueryBudget,
    ) -> StoreResult<(
        Vec<Option<NodeRecord>>,
        coordinode_core::budget::MemoryCharge<'b>,
    )>;

    /// Tracked raw read for the query-execution path: encode the key, apply
    /// node-delta read-your-own-writes, then read the raw record bytes joining
    /// the transaction's OCC read-set (in MVCC mode; direct mode tracks
    /// nothing). Returns the raw MessagePack bytes — the query layer decodes
    /// them (it owns the decode-error contract), while the store owns key
    /// encoding + delta materialisation.
    fn get_raw_tracked(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        node_id: NodeId,
    ) -> StoreResult<Option<Vec<u8>>>;

    /// OCC-tracked raw read of an exact temporal node version (25-byte key at
    /// `valid_from_ms`). Returns raw bytes — the query layer decodes (keeps its
    /// diagnostic contract). `None` when no row exists at that exact version.
    fn get_temporal_raw_tracked(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        node_id: NodeId,
        valid_from_ms: i64,
    ) -> StoreResult<Option<Vec<u8>>>;

    /// Tombstone an exact temporal node version (25-byte key at `valid_from_ms`).
    /// The node's history keeps the removal in `layout`, the history layout
    /// of the node's type.
    fn delete_temporal(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        node_id: NodeId,
        valid_from_ms: i64,
        layout: HistoryLayout,
    ) -> StoreResult<()>;

    /// Untracked raw read (RYOW write-buffer → snapshot → engine): encode the
    /// key and return the raw bytes WITHOUT joining the OCC read-set and
    /// WITHOUT materialising pending deltas. For schema-introspection peeks
    /// that must not affect conflict detection (the transaction must be pinned
    /// to the statement snapshot — see the executor prelude's `sync_txn_state`).
    /// The caller decodes (keeps its diagnostic contract).
    fn peek_raw(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
    ) -> StoreResult<Option<Vec<u8>>>;

    /// Write a non-temporal node record. Overwrites any prior body at
    /// the same key. Buffers on the transaction; applied at commit.
    fn put(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        node_id: NodeId,
        record: &NodeRecord,
    ) -> StoreResult<()>;

    /// Tombstone a non-temporal node record. Idempotent on a missing
    /// key.
    fn delete(&self, txn: &mut Transaction, shard_id: u16, node_id: NodeId) -> StoreResult<()>;

    /// Buffer a document-delta operand for `(shard, id)` (encodes the node
    /// key; `operand` is a pre-built `DocDelta::encode()` blob). Applied via
    /// [`LocalNodeStore::materialize_pending_deltas`] on the next read and
    /// drained at commit — the `SET n.path = x` / `REMOVE n.path` write path.
    ///
    /// # Errors
    ///
    /// A storage failure reading the labels the node had before the
    /// transaction, which the change feed routes the delta by.
    fn buffer_node_delta(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        node_id: NodeId,
        operand: Vec<u8>,
    ) -> StoreResult<()>;

    /// The key prefix that matches every node row in a shard. The query layer
    /// uses it for a full-shard node scan without naming the key encoder.
    fn shard_scan_prefix(&self, shard_id: u16) -> Vec<u8>;

    /// The key prefix that matches every temporal version of one node id.
    fn version_prefix(&self, shard_id: u16, node_id: NodeId) -> Vec<u8>;

    /// OCC-tracked prefix scan over `Partition::Node` for a store-built prefix
    /// (from [`Self::shard_scan_prefix`] / [`Self::version_prefix`]). Returns
    /// `(key, raw bytes)` with the transaction's write-buffer overlaid.
    fn prefix_scan_tracked(
        &self,
        txn: &mut Transaction,
        prefix: &[u8],
    ) -> StoreResult<Vec<(Vec<u8>, Vec<u8>)>>;

    /// The rows [`Self::prefix_scan_tracked`] returns, handed to `visit` one
    /// at a time in key order and never collected, each charged to `budget`
    /// while it is seen: the caller keeps, and pays for, what it retains.
    ///
    /// # Errors
    ///
    /// A storage failure, the budget's refusal, or the first error of `visit`.
    fn prefix_for_each<E>(
        &self,
        txn: &Transaction,
        prefix: &[u8],
        budget: &coordinode_core::budget::QueryBudget,
        visit: impl FnMut(&[u8], &[u8]) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<coordinode_storage::error::StorageError>
            + From<coordinode_core::budget::BudgetStop>;

    /// OCC-tracked, keyset-resumed page of a prefix scan over `Partition::Node`:
    /// the memory-bounded source for a server-side cursor. Reads the committed
    /// snapshot only (no write-buffer overlay), so the cursor path uses it for
    /// read queries and falls back to [`Self::prefix_scan_tracked`] otherwise.
    fn prefix_scan_paged_tracked(
        &self,
        txn: &mut Transaction,
        prefix: &[u8],
        start_after: Option<&[u8]>,
        limit: usize,
    ) -> StoreResult<PagedScan>;

    /// Make `txn`'s commit conditional on the node rows under `keys` (store
    /// keys from a scan) being unchanged since its snapshot. Returns `false`
    /// when one already changed, so the caller reads again without waiting
    /// for the commit to refuse.
    ///
    /// A transaction that derived data from rows it only read (an index
    /// backfill) needs this: at the default level a commit validates its own
    /// writes, and a concurrent write to a row it read would go unnoticed.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn condition_unchanged(&self, txn: &mut Transaction, keys: &[Vec<u8>]) -> StoreResult<bool>;

    /// [`Self::prefix_scan_paged_tracked`] holding the page within
    /// `budget`, every row and every growth of the page charged before it
    /// is copied.
    ///
    /// # Errors
    ///
    /// A storage failure, or the budget's refusal.
    fn prefix_scan_paged_charged(
        &self,
        txn: &mut Transaction,
        prefix: &[u8],
        start_after: Option<&[u8]>,
        limit: usize,
        budget: &coordinode_core::budget::QueryBudget,
    ) -> StoreResult<PagedScan>;

    /// Read the temporal version of a node valid at `at_ms`: returns
    /// the version whose `valid_from <= at_ms` is largest. Returns
    /// `None` if the node has no version at-or-before that instant.
    fn get_at(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
        at_ms: i64,
    ) -> StoreResult<Option<NodeRecord>>;

    /// Write a per-version temporal node record. Each `valid_from`
    /// gets its own key — versions accumulate, prior versions remain
    /// readable through [`Self::get_at`] and [`Self::scan_versions`].
    /// Stage in `txn` the whole of `plan`, a resolved change of temporal node
    /// `node_id`'s timeline, in the history layout `layout` of its type: every
    /// version it writes and removes, and their assertions, commit together
    /// with the rest of `txn` or not at all. Nothing is re-planned and no
    /// step is left to a later mover.
    ///
    /// # Errors
    ///
    /// [`StoreError::Invariant`] for a plan [`timeline::TimelinePlan::validate`]
    /// refuses, before anything is staged; otherwise what a step's write
    /// returns, which leaves `txn` to be abandoned.
    fn apply_timeline_plan(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        node_id: NodeId,
        plan: &timeline::TimelinePlan,
        layout: HistoryLayout,
    ) -> StoreResult<()> {
        plan.validate()
            .map_err(|e| StoreError::Invariant(format!("node {}: {e}", node_id.as_raw())))?;
        for step in &plan.steps {
            match &step.change {
                timeline::PlanChange::Put { record, bounds } => self.put_temporal(
                    txn,
                    shard_id,
                    node_id,
                    step.valid_from,
                    VersionState::new(record, *bounds),
                    layout,
                )?,
                timeline::PlanChange::Remove => {
                    self.delete_temporal(txn, shard_id, node_id, step.valid_from, layout)?;
                }
            }
        }
        Ok(())
    }

    /// Write `state` as the version of temporal node `node_id` starting at
    /// `valid_from_ms`, its history kept in `layout`, the history layout of
    /// the node's type.
    fn put_temporal(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        node_id: NodeId,
        valid_from_ms: i64,
        state: VersionState<'_>,
        layout: HistoryLayout,
    ) -> StoreResult<()>;

    /// The timeline of temporal node `node_id` within valid time `[from,
    /// until)` (`None`: unbounded on that side), as `txn` sees it: every
    /// piece of positive state, deletion or absence, cut at the interval's
    /// ends, each positive or deleted piece naming the version it is read
    /// from. Complete from the canonical versions alone; adjacent pieces of
    /// one observable state are one piece.
    ///
    /// # Errors
    ///
    /// A storage failure, the snapshot past retention, or a version that
    /// does not decode.
    fn timeline(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
        range: (Option<i64>, Option<i64>),
        fields: timeline::TimelineFields,
    ) -> StoreResult<Vec<timeline::TimelinePiece>>;

    /// Where the state of temporal node `node_id` active at `at` ends, as
    /// `txn` sees it: the evidence an ordinary SET without a range is
    /// admitted on ([`timeline::StateEnd::Unbounded`]) or refused by.
    ///
    /// # Errors
    ///
    /// As [`Self::timeline`].
    fn state_end_at(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
        at: i64,
        fields: timeline::TimelineFields,
    ) -> StoreResult<timeline::StateEnd>;

    /// All temporal versions of one node, in valid_from order.
    fn scan_versions(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
    ) -> StoreResult<Vec<(i64, NodeRecord)>>;

    /// Read a non-temporal node at a specific MVCC snapshot seqno
    /// (writes after the snapshot are invisible). Required by the
    /// query layer's MVCC read path.
    fn get_at_seqno(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
        snapshot: lsm_tree::SeqNo,
    ) -> StoreResult<Option<NodeRecord>>;

    /// Existence check at a pinned snapshot — equivalent to
    /// `get_at_seqno(...).is_some()` but skips decoding the
    /// `NodeRecord` body. Use on hot paths (MVCC visibility filter,
    /// reachability) where the caller only needs yes/no.
    fn contains_at_seqno(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
        snapshot: lsm_tree::SeqNo,
    ) -> StoreResult<bool>;

    /// Stateless typed parallel read. Decode while borrowing the selected
    /// storage value, without copying its serialized payload. Return the key
    /// so the caller can retain its OCC dependency independently of the value.
    fn read_record_at_snapshot(
        &self,
        engine: &StorageEngine,
        snapshot: Option<lsm_tree::SeqNo>,
        shard_id: u16,
        node_id: NodeId,
    ) -> StoreResult<(Vec<u8>, Option<NodeRecord>)>;

    /// Stateless raw read of a node record by its already-encoded key, at
    /// `snapshot` (latest when `None`), with no [`Transaction`]. Returns the
    /// raw MessagePack bytes (caller decodes). For background scanners that
    /// hold a node key from a prior scan and want to re-read it without a
    /// transaction.
    fn read_raw_at_snapshot(
        &self,
        engine: &StorageEngine,
        snapshot: Option<lsm_tree::SeqNo>,
        node_key: &[u8],
    ) -> StoreResult<Option<Vec<u8>>>;

    /// Stateless shard walk at `snapshot` (latest when `None`), with no
    /// [`Transaction`]. Invokes `visit(node_id, node_key, record)` for every
    /// non-temporal node record in the shard, in key order; the visitor
    /// returns [`ControlFlow::Break`] to stop early (e.g. a reaper hitting its
    /// per-pass deletion budget). The raw node key is passed through so the
    /// caller can build keyed mutations without re-encoding. Mirrors
    /// [`Self::for_each_in_shard`] but engine-bound (background path) rather
    /// than transaction-bound. One row is read at a time, so what the walk
    /// holds does not grow with the shard.
    ///
    /// `stopped` is asked before the first row and every 1000 rows after it,
    /// those the visitor is not shown included. Returns
    /// [`ControlFlow::Break`] when it ended the walk, and `Continue` when the
    /// rows or the visitor did.
    ///
    /// # Errors
    ///
    /// A read failure, a record that does not decode (its node named), or
    /// what `visit` returns. A caller that did not get an error and did not
    /// stop was shown every node; one that would rather go on past a damaged
    /// record walks the raw rows ([`Self::for_each_row_in_shard`]).
    ///
    /// [`ControlFlow::Break`]: core::ops::ControlFlow::Break
    fn for_each_in_shard_at_snapshot(
        &self,
        engine: &StorageEngine,
        snapshot: Option<lsm_tree::SeqNo>,
        shard_id: u16,
        stopped: &dyn Fn() -> bool,
        visit: &mut ShardVisitor<'_>,
    ) -> StoreResult<core::ops::ControlFlow<()>>;

    /// Rough number of node records held, for progress and sizing.
    ///
    /// Read off LSM metadata, so it costs no scan and counts versions and
    /// tombstones the levels still hold: an upper bound, never a row count.
    fn approximate_count(&self, engine: &StorageEngine) -> StoreResult<usize>;

    /// Watch the node rows written from now on, returned with a snapshot:
    /// every node write is either visible at the snapshot or delivered by
    /// the tap, whatever timestamp it lands at. The tap yields node keys;
    /// decode them with `decode_node_key`. See
    /// [`StorageEngine::tap_writes`] for the guarantee and its cost.
    fn tap_writes(
        &self,
        engine: &StorageEngine,
    ) -> StoreResult<(coordinode_storage::engine::tap::WriteTap, lsm_tree::SeqNo)>;

    /// The nodes of `shard_id` written (created, changed, merged or deleted)
    /// at or after storage seqno `since`, found from the stored version
    /// history in time proportional to those writes. A read at timestamp T
    /// passes T + 1: the result is every node whose state differs from the
    /// snapshot at T, complete for any T still readable.
    fn written_since(
        &self,
        engine: &StorageEngine,
        shard_id: u16,
        since: u64,
    ) -> StoreResult<Vec<NodeId>>;

    /// Every version of temporal node `node_id`, as `(valid_from, record)` in
    /// ascending `valid_from` order, as `txn` sees them: its snapshot with
    /// its own buffered writes over it. Untracked. Empty for a node without
    /// a timeline.
    fn versions(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
    ) -> StoreResult<Vec<(i64, NodeRecord)>>;

    /// Every node row of `shard_id` in key order, raw, streamed from
    /// `engine` at the latest state: each node's own row and each version of
    /// a temporal node, which sort together under the node's id. `visit`
    /// returns [`ControlFlow::Break`] to stop early.
    ///
    /// [`ControlFlow::Break`]: core::ops::ControlFlow::Break
    fn for_each_row_in_shard(
        &self,
        engine: &StorageEngine,
        shard_id: u16,
        visit: &mut RowVisitor<'_>,
    ) -> StoreResult<()>;

    /// Whether what `txn` sees of one row of `node_id` comes from a commit
    /// still in flight when its view was taken: the version valid from
    /// `version`, or the node's own row when `None`
    /// (see [`Transaction::written_in_flight`]).
    ///
    /// # Errors
    ///
    /// The store could not be read.
    fn written_in_flight(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
        version: Option<i64>,
    ) -> StoreResult<bool>;

    /// Iterate every non-temporal node record in a shard, latest
    /// visible seqno. Yields `(NodeId, NodeRecord)` pairs in key
    /// order. Materialised into a `Vec` — callers walking very large
    /// shards (>1M nodes) should prefer [`Self::for_each_in_shard`]
    /// which streams in constant memory.
    fn scan_shard(
        &self,
        txn: &Transaction,
        shard_id: u16,
    ) -> StoreResult<Vec<(NodeId, NodeRecord)>>;

    /// Streaming shard walk. Invokes `visit(node_id, record)` for
    /// every non-temporal entry as `txn` sees them, its own writes
    /// included; bails on the first visitor error.
    /// Constant memory regardless of shard size — unlike
    /// [`Self::scan_shard`] which collects into a `Vec`.
    fn for_each_in_shard(
        &self,
        txn: &Transaction,
        shard_id: u16,
        visit: &mut dyn FnMut(NodeId, NodeRecord) -> StoreResult<()>,
    ) -> StoreResult<()>;

    /// One page of the rows of `shard_id` after the row key `after`, at
    /// most `limit`, in key order, decoded, as `txn` sees them: each node's
    /// own row and each version of a temporal node, named by its owner.
    /// Untracked.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record.
    fn rows_page(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        after: Option<&[u8]>,
        limit: usize,
    ) -> StoreResult<RowPage>;

    /// The row of `owner` (a node, or one version of a temporal node), as
    /// `txn` sees it. Untracked.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record.
    fn row(
        &self,
        txn: &Transaction,
        shard_id: u16,
        owner: EntryOwner,
    ) -> StoreResult<Option<NodeRecord>>;

    /// The latest committed row of `owner`, with the version of its write.
    ///
    /// # Errors
    ///
    /// A storage failure or an undecodable record.
    fn latest_row(
        &self,
        engine: &StorageEngine,
        shard_id: u16,
        owner: EntryOwner,
    ) -> StoreResult<Option<(NodeRecord, u64)>>;

    /// Write the transaction only while the row of `owner` is at `version`
    /// when it commits (`None`: while there is none).
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn expect_row_txn(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        owner: EntryOwner,
        version: Option<u64>,
    ) -> StoreResult<()>;

    /// [`Self::expect_row_txn`] at the condition [`Self::latest_row`] read,
    /// in the engine's form (`Transaction::expect_condition`): a row whose
    /// commit is not known is written only while nothing has written it.
    /// Never for a version a caller supplies.
    ///
    /// # Errors
    ///
    /// A storage failure.
    fn expect_row_condition_txn(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        owner: EntryOwner,
        condition: Option<u64>,
    ) -> StoreResult<()>;
}

/// One page of a shard's rows ([`NodeStore::rows_page`]).
#[derive(Debug, Clone)]
pub struct RowPage {
    /// Each row's owner and record, in key order.
    pub rows: Vec<(EntryOwner, NodeRecord)>,
    /// The key of the last row read, where the next page resumes; `None`
    /// for an empty page.
    pub resume: Option<Vec<u8>>,
    /// No row of the shard follows this page.
    pub exhausted: bool,
}

/// The partitions holding the node rows under `prefix`: a prefix naming one
/// node's versions holds only entries of the temporal timeline; a shorter
/// one spans nodes' own records and versions of temporal nodes.
fn row_partitions(prefix: &[u8]) -> &'static [Partition] {
    if prefix.len() > coordinode_core::graph::node::NODE_KEY_LEN {
        &[Partition::NodeHistory]
    } else {
        &[Partition::Node, Partition::NodeHistory]
    }
}

/// Two key-ordered row lists as one, in key order. Node keys and version
/// keys never coincide, so no row replaces another.
fn merge_rows<V>(a: Vec<(Vec<u8>, V)>, b: Vec<(Vec<u8>, V)>) -> Vec<(Vec<u8>, V)> {
    if b.is_empty() {
        return a;
    }
    if a.is_empty() {
        return b;
    }
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut a, mut b) = (a.into_iter().peekable(), b.into_iter().peekable());
    loop {
        let next = match (a.peek(), b.peek()) {
            (Some((ka, _)), Some((kb, _))) => {
                if ka <= kb {
                    a.next()
                } else {
                    b.next()
                }
            }
            (Some(_), None) => a.next(),
            (None, Some(_)) => b.next(),
            (None, None) => break,
        };
        out.extend(next);
    }
    out
}

/// Pages of node rows from each of `parts`, read with `page` from the same
/// resume point, as one page of at most `limit` in key order: the rows past
/// the `limit` smallest are left for the page after it.
fn merge_pages<S: KeepRevision>(
    parts: &[Partition],
    limit: usize,
    mut page: impl FnMut(Partition) -> StoreResult<PagedScan<S>>,
) -> StoreResult<PagedScan<S>> {
    let mut rows = Vec::new();
    let mut exhausted = true;
    for &part in parts {
        let read = page(part)?;
        exhausted &= read.exhausted;
        rows = merge_rows(rows, read.rows);
    }
    if rows.len() > limit {
        rows.truncate(limit);
        exhausted = false;
    }
    // Resumed after the last row read, a copy of a temporal node's state
    // included, which the page itself leaves out: it is no node row.
    let last_key = rows.last().map(|(k, _)| k.clone());
    rows.retain(|(_, value)| !is_node_copy(S::value(value)));
    Ok(PagedScan {
        rows,
        last_key,
        exhausted,
    })
}

/// Two key-ordered fallible row streams as one, in key order.
struct MergedRows<A: Iterator, B: Iterator> {
    a: core::iter::Peekable<A>,
    b: core::iter::Peekable<B>,
}

impl<K, V, A, B> Iterator for MergedRows<A, B>
where
    K: AsRef<[u8]>,
    A: Iterator<Item = StoreResult<(K, V)>>,
    B: Iterator<Item = StoreResult<(K, V)>>,
{
    type Item = StoreResult<(K, V)>;

    fn next(&mut self) -> Option<Self::Item> {
        // An error is handed on as soon as it is met.
        let take_a = match (self.a.peek(), self.b.peek()) {
            (Some(Ok((ka, _))), Some(Ok((kb, _)))) => ka.as_ref() <= kb.as_ref(),
            (Some(Err(_)), _) | (Some(_), None) => true,
            (_, Some(Err(_))) | (None, Some(_)) => false,
            (None, None) => return None,
        };
        if take_a { self.a.next() } else { self.b.next() }
    }
}

/// The key of the row of `owner`.
fn row_key(shard_id: u16, owner: EntryOwner) -> Vec<u8> {
    let node = NodeId::from_raw(owner.node_id);
    match owner.valid_from {
        Some(valid_from) => encode_temporal_node_key(shard_id, node, valid_from),
        None => encode_node_key(shard_id, node),
    }
}

/// CE single-shard implementation of [`NodeStore`]. Stateless — all
/// storage access flows through the [`Transaction`] passed to each
/// method.
pub struct LocalNodeStore;

/// A list of `len` empty record slots holding room for exactly `len`: built
/// as a boxed slice, whose allocation is its length, so a charge of `len`
/// slots pays for all of it whatever a growing list would round up to.
fn no_records<T>(len: usize) -> Vec<Option<T>> {
    core::iter::repeat_with(|| None)
        .take(len)
        .collect::<Box<[_]>>()
        .into_vec()
}

/// Visit the node records among `rows` of the Node tree, in their order,
/// until `visit` breaks. Broken off when `stopped` came first.
fn visit_records(
    rows: StorageIter,
    stopped: &dyn Fn() -> bool,
    visit: &mut ShardVisitor<'_>,
) -> StoreResult<core::ops::ControlFlow<()>> {
    use core::ops::ControlFlow;
    /// Rows read between two asks of `stopped`.
    const ROWS_BETWEEN_ASKS: usize = 1000;

    for (read, row) in rows.enumerate() {
        if read.is_multiple_of(ROWS_BETWEEN_ASKS) && stopped() {
            return Ok(ControlFlow::Break(()));
        }
        // The key of one version of a temporal node decodes to no node
        // key, and its value is not read.
        let (key, value) = row.into_inner_if(|key| decode_node_key(key).is_some())?;
        let (Some((_, node_id)), Some(value)) = (decode_node_key(&key), value) else {
            continue;
        };
        // A copy of a temporal node's state is no node record.
        if is_node_copy(&value) {
            continue;
        }
        let record = NodeRecord::from_msgpack(&value).map_err(|e| StoreError::Decode {
            kind: "node record",
            message: format!("node {}: {e}", node_id.as_raw()),
        })?;
        if visit(node_id, &key, &record)?.is_break() {
            break;
        }
    }
    Ok(ControlFlow::Continue(()))
}

impl LocalNodeStore {
    /// Visit the latest record of every node of the shard from `first` to
    /// `last`, both included, in the order of their ids: as
    /// [`NodeStore::for_each_in_shard_at_snapshot`] does for all of them,
    /// reading no node outside.
    ///
    /// # Errors
    ///
    /// A storage failure, a record that does not decode, or one of `visit`.
    pub fn for_each_between(
        engine: &StorageEngine,
        shard_id: u16,
        (first, last): (NodeId, NodeId),
        visit: &mut ShardVisitor<'_>,
    ) -> StoreResult<()> {
        let first = encode_node_key(shard_id, first);
        let last = encode_node_key(shard_id, last);
        let rows = engine.range_scan(Partition::Node, &first, &last)?;
        visit_records(rows, &|| false, visit).map(drop)
    }

    fn decode_record(bytes: &[u8]) -> StoreResult<NodeRecord> {
        NodeRecord::from_msgpack(bytes).map_err(|e| StoreError::Decode {
            kind: "node record",
            message: format!("{e}"),
        })
    }

    /// Decode the stored record `bytes` under `charge`: its decode's bound
    /// is charged before the decode, then trued down to what the record
    /// holds past its own struct, which the place it is kept pays for. A
    /// record that does not fit is refused before it is decoded.
    ///
    /// # Errors
    ///
    /// The budget's refusal, a record that does not decode, or one holding
    /// more than its bound: a wrong bound, not memory to reserve after it
    /// was taken ([`StoreError::Invariant`]).
    pub fn decode_record_charged(
        bytes: &[u8],
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<NodeRecord> {
        let before = charge.bytes();
        let decoded = Self::decode_record_reserving(bytes, |bound| charge.grow(bound));
        let held = decoded.as_ref().map_or(0, |(_, held)| *held);
        charge.shrink(charge.bytes() - before - held);
        decoded.map(|(record, _)| record)
    }

    /// Decode the stored record `bytes` once `reserve` has taken its decode's
    /// bound, and return it with what it holds of that past its own struct,
    /// never more: the rest of the bound is the caller's to let go of, all of
    /// it when this fails. For a reader that decodes many under one charge;
    /// [`Self::decode_record_charged`] is this under a charge asked each time.
    ///
    /// # Errors
    ///
    /// As [`Self::decode_record_charged`], the refusal being `reserve`'s.
    pub fn decode_record_reserving(
        bytes: &[u8],
        reserve: impl FnOnce(u64) -> Result<(), coordinode_core::budget::BudgetStop>,
    ) -> StoreResult<(NodeRecord, u64)> {
        let bound = NodeRecord::decode_bound(bytes).map_err(|e| StoreError::Decode {
            kind: "node record",
            message: format!("{e}"),
        })?;
        let bound = bound as u64;
        reserve(bound)?;
        let record = Self::decode_record(bytes)?;
        let held = record.held_bytes() - core::mem::size_of::<NodeRecord>() as u64;
        if held > bound {
            return Err(StoreError::Invariant(format!(
                "a node record holds {held} bytes past its decode bound of {bound}"
            )));
        }
        Ok((record, held))
    }

    /// Hand the node rows under `prefix` as `txn` sees them, its own writes
    /// included, to `visit` in key order, as [`NodeStore::prefix_for_each`]
    /// does, for a reader that charges the rows itself, with what `S` keeps
    /// of each one's revision (see [`Transaction::prefix_for_each_record`]).
    ///
    /// # Errors
    ///
    /// A storage failure, or the first error of `work` or `visit`.
    pub fn prefix_for_each_record<S: KeepRevision, E>(
        txn: &Transaction,
        prefix: &[u8],
        work: impl FnMut(u64) -> Result<(), coordinode_core::budget::BudgetStop>,
        mut visit: impl FnMut(&[u8], &[u8], S) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<coordinode_storage::error::StorageError>
            + From<coordinode_core::budget::BudgetStop>,
    {
        let parts = row_partitions(prefix);
        txn.prefix_for_each_record(parts, prefix, work, |key, value, revision| {
            // A copy of a temporal node's state is no node row.
            if is_node_copy(value) {
                return Ok(());
            }
            visit(key, value, revision)
        })
    }

    /// The page [`NodeStore::prefix_scan_paged_tracked`] reads, its rows
    /// holding what `S` keeps of their revisions.
    ///
    /// # Errors
    ///
    /// A storage failure.
    pub fn prefix_scan_paged_records<S: KeepRevision>(
        txn: &mut Transaction,
        prefix: &[u8],
        start_after: Option<&[u8]>,
        limit: usize,
    ) -> StoreResult<PagedScan<S>> {
        merge_pages(row_partitions(prefix), limit, |part| {
            Ok(txn.prefix_scan_paged_records(part, prefix, start_after, limit)?)
        })
    }

    /// The record [`NodeStore::get_raw_tracked`] reads, as stored, with what
    /// `S` keeps of its revision: the transaction's own changes to the node
    /// are applied first, and a record they made has no revision yet.
    ///
    /// # Errors
    ///
    /// A storage failure, or a buffered change that does not decode.
    pub fn get_raw_record<S: KeepRevision>(
        txn: &mut Transaction,
        shard_id: u16,
        node_id: NodeId,
    ) -> StoreResult<Option<(Vec<u8>, S)>> {
        let key = encode_node_key(shard_id, node_id);
        Self::materialize_pending_deltas(txn, &key)?;
        // Reads are not tracked, as in [`Transaction::get`].
        Ok(txn.read_record_with(Partition::Node, &key, |record| {
            record
                .filter(|(bytes, _)| !is_node_copy(bytes))
                .map(|(bytes, revision)| (bytes.to_vec(), revision))
        })?)
    }

    /// [`NodeStore::get_many_charged`] with what `S` keeps of each record's
    /// revision beside it, from the one batched read.
    ///
    /// # Errors
    ///
    /// As [`NodeStore::get_many_charged`].
    #[allow(clippy::type_complexity)]
    pub fn get_many_records<'b, S: KeepRevision>(
        txn: &Transaction,
        shard_id: u16,
        node_ids: &[NodeId],
        budget: &'b coordinode_core::budget::QueryBudget,
    ) -> StoreResult<(
        Vec<Option<(NodeRecord, S)>>,
        coordinode_core::budget::MemoryCharge<'b>,
    )> {
        Self::collect_charged(txn, shard_id, node_ids, budget, |record, revision| {
            (record, revision)
        })
    }

    /// The records of `node_ids`, each as `keep` makes it of the record and
    /// its revision, in one list with the charge paying for it.
    #[allow(clippy::type_complexity)]
    fn collect_charged<'b, S: KeepRevision, T>(
        txn: &Transaction,
        shard_id: u16,
        node_ids: &[NodeId],
        budget: &'b coordinode_core::budget::QueryBudget,
        keep: impl Fn(NodeRecord, S) -> T,
    ) -> StoreResult<(Vec<Option<T>>, coordinode_core::budget::MemoryCharge<'b>)> {
        // A list longer than memory asks for more than any limit.
        let list = node_ids
            .len()
            .checked_mul(core::mem::size_of::<Option<T>>())
            .and_then(|bytes| u64::try_from(bytes).ok())
            .unwrap_or(u64::MAX);
        let mut charge = budget.reserve(list)?;
        let mut records = no_records(node_ids.len());
        // Each record's struct sits in the list charged above; its heap is
        // charged before it is decoded.
        Self::for_each_record_of(txn, shard_id, node_ids, Some(budget), |slot, record| {
            if let Some((bytes, revision)) = record {
                let record = Self::decode_record_charged(bytes, &mut charge)?;
                records[slot] = Some(keep(record, revision));
            }
            Ok::<(), StoreError>(())
        })?;
        Ok((records, charge))
    }

    /// The record of `node_id` in `snapshot`, or the latest one without it,
    /// with its key and what `S` keeps of its revision: what
    /// [`NodeStore::read_record_at_snapshot`] reads. A record read without a
    /// snapshot names no revision.
    ///
    /// # Errors
    ///
    /// A storage failure, or a record that does not decode.
    #[allow(clippy::type_complexity)]
    pub fn read_revised_at_snapshot<S: KeepRevision>(
        engine: &StorageEngine,
        snapshot: Option<lsm_tree::SeqNo>,
        shard_id: u16,
        node_id: NodeId,
    ) -> StoreResult<(Vec<u8>, Option<(NodeRecord, S)>)> {
        let key = encode_node_key(shard_id, node_id);
        let record = match snapshot {
            Some(snap) => {
                engine.with_snapshot_record(&snap, Partition::Node, &key, |record| {
                    record
                        .filter(|(bytes, _)| !is_node_copy(bytes))
                        .map(|(bytes, revision)| {
                            Ok::<_, StoreError>((Self::decode_record(bytes)?, S::keep(|| revision)))
                        })
                        .transpose()
                })??
            }
            None => {
                let bytes = Self::ordinary(engine.get(Partition::Node, &key)?);
                let record = bytes.as_deref().map(Self::decode_record).transpose()?;
                record.map(|record| (record, S::keep(|| UNKNOWN_REVISION)))
            }
        };
        Ok((key, record))
    }

    /// Visit every node record of shard `shard_id` as `txn` sees them, its own
    /// writes included, handing `visit` its id and its stored bytes where
    /// they are held, never copied: a reader under a budget charges them
    /// first, and the record before it decodes it with
    /// [`Self::decode_record_charged`]. `work` is told of each row read, and
    /// stops the scan with what it fails with. Beside the bytes comes what
    /// `S` keeps of the record's revision.
    ///
    /// # Errors
    ///
    /// A storage failure, or the first error of `work` or `visit`.
    pub fn for_each_stored_in_shard<S: KeepRevision, E>(
        txn: &Transaction,
        shard_id: u16,
        work: impl FnMut(u64) -> Result<(), coordinode_core::budget::BudgetStop>,
        mut visit: impl FnMut(NodeId, &[u8], S) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<coordinode_storage::error::StorageError>
            + From<coordinode_core::budget::BudgetStop>,
    {
        let prefix = Self.shard_scan_prefix(shard_id);
        // The versions of temporal nodes are kept apart, and not walked.
        let parts = &[Partition::Node];
        txn.prefix_for_each_record(parts, &prefix, work, |key, value, revision| {
            match coordinode_core::graph::node::decode_node_key(key) {
                // A copy of a temporal node's state is no node record.
                Some((_, id)) if !is_node_copy(value) => visit(id, value, revision),
                _ => Ok(()),
            }
        })
    }

    /// Read the records of `node_ids` in one batch, handing `each` the index
    /// of every id with its stored bytes where the store holds them, never
    /// copied, or `None` for one without a record of its own: once per id, in
    /// no promised order. A reader that needs one record at a time decodes
    /// and lets go of each there. Under `budget`, the keys and what the read
    /// keeps aside for them are charged before they exist and held until it
    /// returns; a record is for `each` to charge before it decodes it, with
    /// [`Self::decode_record_charged`].
    ///
    /// # Errors
    ///
    /// A storage failure, the budget's refusal, or the first error of `each`.
    pub fn for_each_stored_of<E>(
        txn: &Transaction,
        shard_id: u16,
        node_ids: &[NodeId],
        budget: Option<&coordinode_core::budget::QueryBudget>,
        mut each: impl FnMut(usize, Option<&[u8]>) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<coordinode_storage::error::StorageError>
            + From<coordinode_core::budget::BudgetStop>,
    {
        Self::for_each_record_of(txn, shard_id, node_ids, budget, |slot, record| {
            each(slot, record.map(|(bytes, ())| bytes))
        })
    }

    /// [`Self::for_each_stored_of`] handing `each` what `S` keeps of every
    /// record's revision beside its bytes.
    ///
    /// # Errors
    ///
    /// As [`Self::for_each_stored_of`].
    pub fn for_each_record_of<S: KeepRevision, E>(
        txn: &Transaction,
        shard_id: u16,
        node_ids: &[NodeId],
        budget: Option<&coordinode_core::budget::QueryBudget>,
        mut each: impl FnMut(usize, Option<(&[u8], S)>) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<coordinode_storage::error::StorageError>
            + From<coordinode_core::budget::BudgetStop>,
    {
        use coordinode_core::graph::node::{NODE_KEY_LEN, push_node_key};
        let _keys = match budget {
            Some(budget) => Some(
                budget.reserve(
                    node_ids
                        .len()
                        .checked_mul(NODE_KEY_LEN + core::mem::size_of::<&[u8]>())
                        .and_then(|bytes| u64::try_from(bytes).ok())
                        .unwrap_or(u64::MAX),
                )?,
            ),
            None => None,
        };
        // Every key laid end to end in one buffer holding exactly them, and
        // a list of views into it holding exactly one per key.
        let mut keys = Vec::with_capacity(node_ids.len() * NODE_KEY_LEN);
        for id in node_ids {
            push_node_key(&mut keys, shard_id, *id);
        }
        let mut key_refs: Vec<&[u8]> = Vec::with_capacity(node_ids.len());
        key_refs.extend(
            keys.as_chunks::<NODE_KEY_LEN>()
                .0
                .iter()
                .map(<[u8; NODE_KEY_LEN]>::as_slice),
        );
        txn.multi_read_records_each(Partition::Node, &key_refs, budget, |slot, record| {
            // A copy of a temporal node's state is no node record.
            each(slot, record.filter(|(bytes, _)| !is_node_copy(bytes)))
        })
    }

    /// `bytes` as a node record read, a copy of a temporal node's state
    /// read as no record.
    fn ordinary<B: AsRef<[u8]>>(bytes: Option<B>) -> Option<B> {
        bytes.filter(|b| !is_node_copy(b.as_ref()))
    }

    fn encode_record(record: &NodeRecord) -> StoreResult<Vec<u8>> {
        record.to_msgpack().map_err(|e| StoreError::Decode {
            kind: "node record",
            message: format!("encode: {e}"),
        })
    }

    /// Stage in `txn` moving the history of temporal node `node_id` to the
    /// layout `target`, as `txn`'s snapshot holds it: what the history
    /// asserts is unchanged, only where each state lives. Returns how many
    /// assertions moved; none once the history is in `target`.
    ///
    /// # Errors
    ///
    /// A storage failure, a history that does not decode, or `txn` without
    /// a snapshot.
    pub fn relayout_history(
        txn: &mut Transaction,
        shard_id: u16,
        node_id: NodeId,
        target: HistoryLayout,
    ) -> StoreResult<usize> {
        history::relayout(txn, shard_id, node_id, target)
    }

    /// Up to `limit` temporal nodes of type `label` in shard `shard_id` with
    /// a history, after `after` in id order, as the store view `view` holds
    /// the histories, and whether none is left past them. A node is of the
    /// type its states name (a temporal node never changes type); one whose
    /// every assertion is a removal names none and is passed over. Each
    /// assertion read counts one unit of `budget`'s work.
    ///
    /// # Errors
    ///
    /// A storage failure, the budget's refusal or a history that does not
    /// decode.
    pub fn temporal_nodes_of(
        engine: &StorageEngine,
        view: lsm_tree::SeqNo,
        shard_id: u16,
        label: coordinode_core::schema::label_id::LabelId,
        after: Option<NodeId>,
        limit: usize,
        budget: &coordinode_core::budget::QueryBudget,
    ) -> StoreResult<(Vec<NodeId>, bool)> {
        let undecodable = |message: &str| StoreError::Decode {
            kind: "node history",
            message: message.to_owned(),
        };
        let shard = coordinode_core::graph::node::node_history_shard_prefix(shard_id);
        let start = match after {
            // Past every assertion of `after`: its prefix with the last byte
            // raised (`:` is below 0xFF).
            Some(node) => {
                let mut start =
                    coordinode_core::graph::node::node_history_id_prefix(shard_id, node);
                if let Some(last) = start.last_mut() {
                    *last = last.wrapping_add(1);
                }
                start
            }
            None => shard.clone(),
        };
        let mut end = shard.clone();
        if let Some(last) = end.last_mut() {
            *last = last.wrapping_add(1);
        }
        let mut reader = history::BlockReader::new(engine, view, budget);
        let mut found = Vec::new();
        // The node being read and whether its type is settled.
        let mut current: Option<(NodeId, bool)> = None;
        for guard in engine.snapshot_range_iter(&view, Partition::NodeHistory, &start, &end)? {
            budget.work(1)?;
            let (key, value) = guard
                .into_inner()
                .map_err(coordinode_storage::error::StorageError::from)?;
            let id = coordinode_core::graph::node::decode_node_history_key(&key)
                .ok_or_else(|| undecodable("a key under the histories names no assertion"))?;
            match current {
                Some((node, _)) if node == id.node_id => {}
                _ => {
                    if found.len() >= limit {
                        return Ok((found, false));
                    }
                    current = Some((id.node_id, false));
                    // Blocks are shared within one node's history only: what
                    // the last node's reads held goes with it.
                    reader = history::BlockReader::new(engine, view, budget);
                }
            }
            if current.is_some_and(|(_, settled)| settled) {
                continue;
            }
            if let history::Asserted::State(_, record) =
                reader.resolve(shard_id, id.node_id, id.valid_from, id.commit, &value)?
            {
                if record.primary_label() == Some(label) {
                    found.push(id.node_id);
                }
                current = Some((id.node_id, true));
            }
        }
        Ok((found, true))
    }

    /// The versions of temporal node `node_id` as the database knew them at
    /// system time `known_at`: for every valid start, the state the last
    /// assertion committed at or before `known_at` states, unless that
    /// assertion removed the version, handed to `visit` in valid start order
    /// with the version's bounds and encoded record.
    ///
    /// Read from the node's history at the newest view, never from an older
    /// one, so the answer holds however long ago `known_at` is: a version
    /// written or corrected later is passed over, not mistaken for what was
    /// known. Each assertion read counts one unit of `budget`'s work; the
    /// latest one of the version being read is held, and charged, until the
    /// next version starts. `visit` keeps, and pays for, what it retains.
    ///
    /// # Errors
    ///
    /// A storage failure, the budget's refusal, an assertion that does not
    /// decode, or the first error of `visit`.
    pub fn versions_known_at<E>(
        engine: &StorageEngine,
        shard_id: u16,
        node_id: NodeId,
        known_at: coordinode_core::txn::timestamp::Timestamp,
        budget: &coordinode_core::budget::QueryBudget,
        mut visit: impl FnMut(i64, VersionBounds, &[u8]) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<coordinode_storage::error::StorageError>
            + From<coordinode_core::budget::BudgetStop>
            + From<StoreError>,
    {
        Self::known_at_under(
            engine,
            &coordinode_core::graph::node::node_history_id_prefix(shard_id, node_id),
            |a| a.shard_id == shard_id && a.node_id == node_id,
            known_at,
            budget,
            |_, valid_from, bounds, record| visit(valid_from, bounds, record),
        )
    }

    /// [`Self::versions_known_at`] for every temporal node of shard
    /// `shard_id` with history, one after another in NodeId order: `visit`
    /// receives each node's versions known at `known_at` with the node, and
    /// every version of one node before any of the next. A node whose every
    /// version was removed by then, or first written after it, is not visited.
    ///
    /// # Errors
    ///
    /// As [`Self::versions_known_at`].
    pub fn shard_versions_known_at<E>(
        engine: &StorageEngine,
        shard_id: u16,
        known_at: coordinode_core::txn::timestamp::Timestamp,
        budget: &coordinode_core::budget::QueryBudget,
        visit: impl FnMut(NodeId, i64, VersionBounds, &[u8]) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<coordinode_storage::error::StorageError>
            + From<coordinode_core::budget::BudgetStop>
            + From<StoreError>,
    {
        Self::known_at_under(
            engine,
            &coordinode_core::graph::node::node_history_shard_prefix(shard_id),
            |a| a.shard_id == shard_id,
            known_at,
            budget,
            visit,
        )
    }

    /// The assertions under `prefix`, each of which `owns` must accept,
    /// reduced to the versions known at `known_at`: the shared walk of
    /// [`Self::versions_known_at`] and [`Self::shard_versions_known_at`].
    fn known_at_under<E>(
        engine: &StorageEngine,
        prefix: &[u8],
        owns: impl Fn(&coordinode_core::graph::node::AssertionId) -> bool,
        known_at: coordinode_core::txn::timestamp::Timestamp,
        budget: &coordinode_core::budget::QueryBudget,
        mut visit: impl FnMut(NodeId, i64, VersionBounds, &[u8]) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<coordinode_storage::error::StorageError>
            + From<coordinode_core::budget::BudgetStop>
            + From<StoreError>,
    {
        let undecodable = |message: &str| StoreError::Decode {
            kind: "node history",
            message: message.to_owned(),
        };
        // The last assertion known at `known_at` of the version being read:
        // its identity and its directory value.
        let mut latest: Option<coordinode_core::graph::node::AssertionId> = None;
        let mut held_value: Vec<u8> = Vec::new();
        let view = engine.snapshot();
        let mut blocks = history::BlockReader::new(engine, view, budget);
        let mut flush =
            |assertion: coordinode_core::graph::node::AssertionId, value: &[u8]| -> Result<(), E> {
                match blocks.resolve(
                    assertion.shard_id,
                    assertion.node_id,
                    assertion.valid_from,
                    assertion.commit,
                    value,
                )? {
                    history::Asserted::State(bounds, record) => {
                        // A state is handed on encoded, as stored.
                        budget.work(1)?;
                        visit(
                            assertion.node_id,
                            assertion.valid_from,
                            bounds,
                            &Self::encode_record(&record)?,
                        )
                    }
                    history::Asserted::Removed => Ok(()),
                }
            };
        for guard in engine.snapshot_prefix_iter(&view, Partition::NodeHistory, prefix)? {
            budget.work(1)?;
            let (key, value) = guard
                .into_inner()
                .map_err(coordinode_storage::error::StorageError::from)?;
            let assertion = coordinode_core::graph::node::decode_node_history_key(&key)
                .filter(&owns)
                .ok_or_else(|| undecodable("a key under a history names no assertion of it"))?;
            // The previous version ends where another starts: what was known
            // of it is settled.
            if let Some(previous) = latest
                .take_if(|a| (a.node_id, a.valid_from) != (assertion.node_id, assertion.valid_from))
            {
                flush(previous, &held_value)?;
            }
            // Assertions of one version come in commit order: those committed
            // after `known_at` were not known then, and neither is any later.
            if assertion.commit > known_at.as_raw() {
                continue;
            }
            held_value.clear();
            held_value.extend_from_slice(&value);
            latest = Some(assertion);
        }
        match latest {
            Some(assertion) => flush(assertion, &held_value),
            None => Ok(()),
        }
    }

    /// Every stored row of shard `shard_id` at `snapshot`, in key order: its
    /// owner and its encoded record. The record bytes are shared slices of
    /// what the scan read, so a caller looking at a record's labels alone
    /// copies nothing, however large the record. Keys that are no node row
    /// of the shard are skipped.
    ///
    /// # Errors
    ///
    /// The snapshot is no longer retained or the scan could not start; each
    /// item carries a read failure.
    pub fn encoded_rows_at(
        engine: &StorageEngine,
        snapshot: u64,
        shard_id: u16,
    ) -> StoreResult<
        impl Iterator<Item = StoreResult<(EntryOwner, impl core::ops::Deref<Target = [u8]> + use<>)>>
        + use<>,
    > {
        let prefix = LocalNodeStore.shard_scan_prefix(shard_id);
        // Nodes' own records and versions of temporal nodes, in one order.
        let rows = |part| -> StoreResult<_> {
            Ok(engine
                .snapshot_prefix_iter(&snapshot, part, &prefix)?
                .map(|guard| guard.into_inner().map_err(StoreError::from)))
        };
        let rows = MergedRows {
            a: rows(Partition::Node)?.peekable(),
            b: rows(Partition::NodeHistory)?.peekable(),
        };
        Ok(rows.filter_map(move |row| {
            let (key, value) = match row {
                Ok(pair) => pair,
                Err(e) => return Some(Err(e)),
            };
            // A copy of a temporal node's state is no node row.
            if is_node_copy(&value) {
                return None;
            }
            let owner = match decode_node_key(&key) {
                Some((shard, id)) if shard == shard_id => EntryOwner::node(id.as_raw()),
                Some(_) => return None,
                None => match decode_temporal_node_key(&key) {
                    Some((shard, id, valid_from)) if shard == shard_id => {
                        EntryOwner::version(id.as_raw(), valid_from)
                    }
                    _ => return None,
                },
            };
            Some(Ok((owner, value)))
        }))
    }

    /// Whether a staged write of `key` in `partition` writes a node row: a
    /// node's own record, or a version of a temporal node in its timeline.
    pub fn is_row_write(partition: Partition, key: &[u8]) -> bool {
        matches!(partition, Partition::Node | Partition::NodeHistory)
            && Partition::of_node_row(key) == partition
    }

    /// Whether the writes staged in `buffer` replace or remove the record of
    /// node `node_id`. A change staged as a merge operand is not in a write
    /// buffer.
    pub fn is_written_in(
        buffer: &coordinode_storage::engine::transaction::WriteBuffer,
        shard_id: u16,
        node_id: NodeId,
    ) -> bool {
        buffer.contains_key(&(Partition::Node, encode_node_key(shard_id, node_id)))
    }

    /// The version of the commit that last wrote the node row `key`, as
    /// `txn` conditions on it (`Transaction::record_condition`).
    ///
    /// # Errors
    ///
    /// A storage failure.
    pub fn row_condition(txn: &mut Transaction, key: &[u8]) -> StoreResult<Option<u64>> {
        Ok(txn.record_condition(Partition::of_node_row(key), key)?)
    }

    /// The trees of this namespace that hold node rows: nodes' own records
    /// and the versions of temporal nodes. What a reader of node rows names
    /// when it tells which commits in flight can change what it reads.
    pub fn row_trees(engine: &StorageEngine) -> [TreeId; 2] {
        [
            engine.tree_id(Partition::Node),
            engine.tree_id(Partition::NodeHistory),
        ]
    }

    /// Whether shard `shard_id` stores any node row at seqno `at`: a node's
    /// own record or a version of a temporal node.
    ///
    /// # Errors
    ///
    /// The view is no longer retained, or a read fails.
    pub fn holds_rows_at(engine: &StorageEngine, shard_id: u16, at: u64) -> StoreResult<bool> {
        let prefix = LocalNodeStore.shard_scan_prefix(shard_id);
        for part in [Partition::Node, Partition::NodeHistory] {
            if let Some(row) = engine.snapshot_prefix_iter(&at, part, &prefix)?.next() {
                row.into_inner()
                    .map_err(coordinode_storage::error::StorageError::from)?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The storage key of `node_id`'s record on `shard_id`: what a writer
    /// that stages changes by key (a conditioned page, a document delta)
    /// names the record by.
    pub fn record_key(shard_id: u16, node_id: NodeId) -> Vec<u8> {
        encode_node_key(shard_id, node_id)
    }

    /// Read-your-own-writes for buffered document deltas (`SET n.path = x`):
    /// apply every pending [`DocDelta`](coordinode_core::graph::doc_delta::DocDelta)
    /// for `node_key` against the current record and buffer the materialised
    /// result, so a subsequent read in the same transaction sees the update.
    /// Drains the applied deltas (idempotent on a second call). The deltas
    /// are applied as the commit's merge applies them, so the read sees what
    /// will be stored. A node-modality concern that the modality-agnostic
    /// [`Transaction`] does not own.
    pub fn materialize_pending_deltas(txn: &mut Transaction, node_key: &[u8]) -> StoreResult<()> {
        if !txn.node_deltas().iter().any(|(k, _)| k == node_key) {
            return Ok(());
        }
        // The current value is read untracked: this is an internal
        // read-modify-write, not a user read joining the OCC set.
        let Some(record) = Self::post_state(txn, node_key)? else {
            return Ok(());
        };
        txn.node_deltas_mut().retain(|(k, _)| k != node_key);
        let new_bytes = record.to_msgpack().map_err(|e| StoreError::Decode {
            kind: "node record",
            message: format!("RYOW encode: {e}"),
        })?;
        txn.put(Partition::Node, node_key, &new_bytes)?;
        Ok(())
    }

    /// The record at `node_key` as the transaction leaves it: its buffered
    /// or stored record with the transaction's pending document deltas
    /// applied, staging nothing. `None` for a record the transaction deletes
    /// or that does not exist and has no pending deltas.
    ///
    /// # Errors
    ///
    /// A storage failure, or a record or delta that does not decode.
    pub fn post_state(txn: &Transaction, node_key: &[u8]) -> StoreResult<Option<NodeRecord>> {
        let base = Self::ordinary(txn.read_untracked(Partition::of_node_row(node_key), node_key)?);
        Self::fold_pending(txn, node_key, base)
    }

    /// [`Self::post_state`] through the transaction's tracked read: the read
    /// joins the transaction's read set as any user read does, and the
    /// pending deltas stay pending, so a writer that changes the record
    /// with deltas can read it between them without folding them into a
    /// whole write.
    ///
    /// # Errors
    ///
    /// A storage failure, or a record or delta that does not decode.
    ///
    /// Also returns the size of the stored or buffered record the deltas
    /// apply to, which tells a writer whether rewriting the record whole is
    /// cheap.
    pub fn post_state_tracked(
        txn: &mut Transaction,
        node_key: &[u8],
    ) -> StoreResult<Option<(NodeRecord, usize)>> {
        let base = Self::ordinary(txn.get(Partition::of_node_row(node_key), node_key)?);
        let size = base.as_ref().map_or(0, Vec::len);
        Ok(Self::fold_pending(txn, node_key, base)?.map(|record| (record, size)))
    }

    /// `base` (the record as stored or buffered) with the transaction's
    /// pending document deltas for `node_key` applied.
    fn fold_pending(
        txn: &Transaction,
        node_key: &[u8],
        base: Option<Vec<u8>>,
    ) -> StoreResult<Option<NodeRecord>> {
        use coordinode_core::graph::doc_delta::{DocDelta, PREFIX_DOC_DELTA};

        let mut deltas = Vec::new();
        for (_, operand) in txn.node_deltas().iter().filter(|(k, _)| k == node_key) {
            let decoded = match operand.split_first() {
                Some((&PREFIX_DOC_DELTA, body)) => {
                    DocDelta::decode(body).map_err(|e| StoreError::Decode {
                        kind: "document delta",
                        message: e.to_string(),
                    })?
                }
                _ => {
                    return Err(StoreError::Decode {
                        kind: "document delta",
                        message: "operand without the document-delta prefix".to_string(),
                    });
                }
            };
            deltas.push(decoded);
        }
        let mut record = match base {
            Some(bytes) => NodeRecord::from_msgpack(&bytes).map_err(|e| StoreError::Decode {
                kind: "node record",
                message: e.to_string(),
            })?,
            None if deltas.is_empty() => return Ok(None),
            None => NodeRecord::with_labels(Vec::new()),
        };
        coordinode_storage::engine::merge::apply_doc_deltas_to_record(&mut record, &deltas);
        Ok(Some(record))
    }
}

impl NodeStore for LocalNodeStore {
    fn get(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
    ) -> StoreResult<Option<NodeRecord>> {
        let key = encode_node_key(shard_id, node_id);
        match Self::ordinary(txn.read_untracked(Partition::Node, &key)?) {
            Some(bytes) => Self::decode_record(&bytes).map(Some),
            None => Ok(None),
        }
    }

    fn get_many(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_ids: &[NodeId],
    ) -> StoreResult<Vec<Option<NodeRecord>>> {
        let mut records = no_records(node_ids.len());
        Self::for_each_stored_of(txn, shard_id, node_ids, None, |slot, bytes| {
            records[slot] = bytes.map(Self::decode_record).transpose()?;
            Ok::<(), StoreError>(())
        })?;
        Ok(records)
    }

    fn get_many_charged<'b>(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_ids: &[NodeId],
        budget: &'b coordinode_core::budget::QueryBudget,
    ) -> StoreResult<(
        Vec<Option<NodeRecord>>,
        coordinode_core::budget::MemoryCharge<'b>,
    )> {
        Self::collect_charged(txn, shard_id, node_ids, budget, |record, ()| record)
    }

    fn get_raw_tracked(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        node_id: NodeId,
    ) -> StoreResult<Option<Vec<u8>>> {
        let record = Self::get_raw_record(txn, shard_id, node_id)?;
        Ok(record.map(|(bytes, ())| bytes))
    }

    fn peek_raw(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
    ) -> StoreResult<Option<Vec<u8>>> {
        let key = encode_node_key(shard_id, node_id);
        Ok(Self::ordinary(txn.read_untracked(Partition::Node, &key)?))
    }

    fn get_temporal_raw_tracked(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        node_id: NodeId,
        valid_from_ms: i64,
    ) -> StoreResult<Option<Vec<u8>>> {
        let key = encode_temporal_node_key(shard_id, node_id, valid_from_ms);
        Ok(txn.get(Partition::NodeHistory, &key)?)
    }

    fn delete_temporal(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        node_id: NodeId,
        valid_from_ms: i64,
        layout: HistoryLayout,
    ) -> StoreResult<()> {
        let key = encode_temporal_node_key(shard_id, node_id, valid_from_ms);
        txn.note_node_basis(&key, None)?;
        txn.delete(Partition::NodeHistory, &key)?;
        // The canonical history keeps that this commit removed the version.
        history::stage(
            txn,
            shard_id,
            node_id,
            valid_from_ms,
            history::Asserted::Removed,
            layout,
        )
    }

    fn put(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        node_id: NodeId,
        record: &NodeRecord,
    ) -> StoreResult<()> {
        let key = encode_node_key(shard_id, node_id);
        let body = Self::encode_record(record)?;
        // The labels the record replaces route the write to the subscribers
        // of those it gains or loses: bound here once, unless the writer
        // bound them already from its own read.
        txn.note_node_basis(&key, None)?;
        txn.put(Partition::Node, &key, &body)?;
        Ok(())
    }

    fn delete(&self, txn: &mut Transaction, shard_id: u16, node_id: NodeId) -> StoreResult<()> {
        // Destroying the identity invalidates every reference right held on
        // it, so the deletion says so: an attempt attaching an edge to this
        // node has stated that the node stays, and the two cannot both be
        // right. Without this the write sets are disjoint (one deletes a node
        // row, the other merges into an adjacency list) and validation admits
        // both, leaving an edge pointing at a node that no longer exists.
        let generation = txn.schema_generation();
        txn.claim(Claim::new(
            ClaimScope::Node(node_id),
            ClaimPredicate::EndpointDestroyed,
            generation,
        ));
        let key = encode_node_key(shard_id, node_id);
        // A tombstone carries no labels: the change feed routes the removal
        // to the subscribers of those the node had.
        txn.note_node_basis(&key, None)?;
        txn.delete(Partition::Node, &key)?;
        Ok(())
    }

    fn buffer_node_delta(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        node_id: NodeId,
        operand: Vec<u8>,
    ) -> StoreResult<()> {
        let key = encode_node_key(shard_id, node_id);
        txn.push_node_delta(key, operand)?;
        Ok(())
    }

    fn shard_scan_prefix(&self, shard_id: u16) -> Vec<u8> {
        // The shard component of the node key: everything before the node id.
        // A prefix scan with this bytes matches every node row in the shard
        // (both 16-byte non-temporal and 25-byte temporal keys).
        encode_node_key(shard_id, NodeId::from_raw(0))[..8].to_vec()
    }

    fn version_prefix(&self, shard_id: u16, node_id: NodeId) -> Vec<u8> {
        temporal_node_id_prefix(shard_id, node_id)
    }

    fn prefix_scan_tracked(
        &self,
        txn: &mut Transaction,
        prefix: &[u8],
    ) -> StoreResult<Vec<(Vec<u8>, Vec<u8>)>> {
        let mut rows = Vec::new();
        for &part in row_partitions(prefix) {
            rows = merge_rows(rows, txn.prefix_scan(part, prefix)?);
        }
        rows.retain(|(_, value)| !is_node_copy(value));
        Ok(rows)
    }

    fn prefix_for_each<E>(
        &self,
        txn: &Transaction,
        prefix: &[u8],
        budget: &coordinode_core::budget::QueryBudget,
        visit: impl FnMut(&[u8], &[u8]) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<coordinode_storage::error::StorageError>
            + From<coordinode_core::budget::BudgetStop>,
    {
        let mut visit = visit;
        txn.prefix_for_each_merged(row_partitions(prefix), prefix, budget, |key, value| {
            // A copy of a temporal node's state is no node row.
            if is_node_copy(value) {
                return Ok(());
            }
            visit(key, value)
        })
    }

    fn prefix_scan_paged_tracked(
        &self,
        txn: &mut Transaction,
        prefix: &[u8],
        start_after: Option<&[u8]>,
        limit: usize,
    ) -> StoreResult<PagedScan> {
        Self::prefix_scan_paged_records(txn, prefix, start_after, limit)
    }

    fn prefix_scan_paged_charged(
        &self,
        txn: &mut Transaction,
        prefix: &[u8],
        start_after: Option<&[u8]>,
        limit: usize,
        budget: &coordinode_core::budget::QueryBudget,
    ) -> StoreResult<PagedScan> {
        merge_pages(row_partitions(prefix), limit, |part| {
            Ok(txn.prefix_scan_paged_charged(part, prefix, start_after, limit, budget)?)
        })
    }

    fn condition_unchanged(&self, txn: &mut Transaction, keys: &[Vec<u8>]) -> StoreResult<bool> {
        // A snapshot at S sees the versions below S; a row whose latest
        // version is at or above it changed after the rows were read. A row
        // of unknown commit was written before any snapshot.
        let seen_below = txn.snapshot();
        for key in keys {
            let part = Partition::of_node_row(key);
            let version = txn.record_condition(part, key)?;
            if seen_below.is_some_and(|s| version.is_some_and(|v| v >= s)) {
                return Ok(false);
            }
            txn.expect_condition(part, key, version)?;
        }
        Ok(true)
    }

    fn get_at(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
        at_ms: i64,
    ) -> StoreResult<Option<NodeRecord>> {
        // Walk all versions for the id; pick the largest valid_from
        // <= at_ms. The per-id prefix is small (versions per node is
        // O(few hundred) typical), so an in-memory pick is fine and
        // avoids a reverse-seek API on the engine.
        let prefix = temporal_node_id_prefix(shard_id, node_id);
        let mut best: Option<(i64, Vec<u8>)> = None;
        for (key, value) in txn.base_prefix_scan(Partition::NodeHistory, &prefix)? {
            let Some((_, _, vf)) = decode_temporal_node_key(&key) else {
                continue;
            };
            if vf > at_ms {
                continue;
            }
            match &best {
                Some((cur, _)) if *cur >= vf => {}
                _ => best = Some((vf, value)),
            }
        }
        match best {
            Some((_, bytes)) => Self::decode_record(&bytes).map(Some),
            None => Ok(None),
        }
    }

    fn put_temporal(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        node_id: NodeId,
        valid_from_ms: i64,
        VersionState { record, bounds }: VersionState<'_>,
        layout: HistoryLayout,
    ) -> StoreResult<()> {
        let key = encode_temporal_node_key(shard_id, node_id, valid_from_ms);
        let body = Self::encode_record(record)?;
        // The canonical history keeps the version's whole state as this
        // commit leaves it, under the commit: a later commit stating the same
        // version adds its own assertion beside this one.
        history::stage(
            txn,
            shard_id,
            node_id,
            valid_from_ms,
            history::Asserted::State(bounds, record.clone()),
            layout,
        )?;
        // As for a non-temporal record: the version's labels before. The
        // version's entry in the timeline holds its state as now known.
        txn.note_node_basis(&key, None)?;
        txn.put(Partition::NodeHistory, &key, &body)?;
        Ok(())
    }

    fn timeline(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
        (from, until): (Option<i64>, Option<i64>),
        fields: timeline::TimelineFields,
    ) -> StoreResult<Vec<timeline::TimelinePiece>> {
        let versions = timeline::versions(txn, shard_id, node_id)?;
        Ok(timeline::clip(
            timeline::pieces_of(versions, fields),
            from,
            until,
        ))
    }

    fn state_end_at(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
        at: i64,
        fields: timeline::TimelineFields,
    ) -> StoreResult<timeline::StateEnd> {
        let versions = timeline::versions(txn, shard_id, node_id)?;
        Ok(timeline::end_at(&timeline::pieces_of(versions, fields), at))
    }

    fn scan_versions(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
    ) -> StoreResult<Vec<(i64, NodeRecord)>> {
        let prefix = temporal_node_id_prefix(shard_id, node_id);
        let mut out = Vec::new();
        for (key, value) in txn.base_prefix_scan(Partition::NodeHistory, &prefix)? {
            let Some((_, _, vf)) = decode_temporal_node_key(&key) else {
                continue;
            };
            out.push((vf, Self::decode_record(&value)?));
        }
        // Engine returns keys in sorted byte order; the valid_from
        // suffix uses sortable encoding so the natural iteration order
        // is already chronological. Documented invariant.
        Ok(out)
    }

    fn get_at_seqno(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
        snapshot: lsm_tree::SeqNo,
    ) -> StoreResult<Option<NodeRecord>> {
        let key = encode_node_key(shard_id, node_id);
        match txn.snapshot_get_at(snapshot, Partition::Node, &key)? {
            Some(bytes) => Self::decode_record(&bytes).map(Some),
            None => Ok(None),
        }
    }

    fn contains_at_seqno(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
        snapshot: lsm_tree::SeqNo,
    ) -> StoreResult<bool> {
        let key = encode_node_key(shard_id, node_id);
        Ok(Self::ordinary(txn.snapshot_get_at(snapshot, Partition::Node, &key)?).is_some())
    }

    fn read_record_at_snapshot(
        &self,
        engine: &StorageEngine,
        snapshot: Option<lsm_tree::SeqNo>,
        shard_id: u16,
        node_id: NodeId,
    ) -> StoreResult<(Vec<u8>, Option<NodeRecord>)> {
        let (key, record) = Self::read_revised_at_snapshot(engine, snapshot, shard_id, node_id)?;
        Ok((key, record.map(|(record, ())| record)))
    }

    fn read_raw_at_snapshot(
        &self,
        engine: &StorageEngine,
        snapshot: Option<lsm_tree::SeqNo>,
        node_key: &[u8],
    ) -> StoreResult<Option<Vec<u8>>> {
        let bytes = match snapshot {
            Some(snap) => engine
                .snapshot_get(&snap, Partition::Node, node_key)?
                .map(|b| b.to_vec()),
            None => engine.get(Partition::Node, node_key)?.map(|b| b.to_vec()),
        };
        Ok(Self::ordinary(bytes))
    }

    fn for_each_in_shard_at_snapshot(
        &self,
        engine: &StorageEngine,
        snapshot: Option<lsm_tree::SeqNo>,
        shard_id: u16,
        stopped: &dyn Fn() -> bool,
        visit: &mut ShardVisitor<'_>,
    ) -> StoreResult<core::ops::ControlFlow<()>> {
        let prefix = self.shard_scan_prefix(shard_id);
        let rows = match snapshot {
            Some(snap) => engine.snapshot_prefix_iter(&snap, Partition::Node, &prefix)?,
            None => engine.prefix_scan(Partition::Node, &prefix)?,
        };
        visit_records(rows, stopped, visit)
    }

    fn approximate_count(&self, engine: &StorageEngine) -> StoreResult<usize> {
        // The timeline's own records count too: an upper bound either way.
        // Two counts of stored entries, each below the address space, sum
        // within usize on 64-bit targets.
        Ok(engine.approximate_len(Partition::Node)?
            + engine.approximate_len(Partition::NodeHistory)?)
    }

    fn tap_writes(
        &self,
        engine: &StorageEngine,
    ) -> StoreResult<(coordinode_storage::engine::tap::WriteTap, lsm_tree::SeqNo)> {
        Ok(engine.tap_writes(Partition::Node)?)
    }

    fn written_since(
        &self,
        engine: &StorageEngine,
        shard_id: u16,
        since: u64,
    ) -> StoreResult<Vec<NodeId>> {
        // A temporal node's versions each have a key of their own: a write to
        // any of them changes the node.
        let mut nodes: Vec<NodeId> = Vec::new();
        for part in [Partition::Node, Partition::NodeHistory] {
            nodes.extend(
                engine
                    .changed_keys_since(part, since)?
                    .iter()
                    .filter_map(|key| coordinode_core::graph::node::decode_written_node(key))
                    .filter(|(shard, _)| *shard == shard_id)
                    .map(|(_, id)| id),
            );
        }
        nodes.sort_unstable();
        nodes.dedup();
        Ok(nodes)
    }

    fn versions(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
    ) -> StoreResult<Vec<(i64, NodeRecord)>> {
        let rows = txn.prefix_scan(
            Partition::NodeHistory,
            &temporal_node_id_prefix(shard_id, node_id),
        )?;
        let mut versions = Vec::with_capacity(rows.len());
        for (key, value) in rows {
            if let Some((_, _, valid_from)) =
                coordinode_core::graph::node::decode_temporal_node_key(&key)
            {
                versions.push((valid_from, Self::decode_record(&value)?));
            }
        }
        Ok(versions)
    }

    fn for_each_row_in_shard(
        &self,
        engine: &StorageEngine,
        shard_id: u16,
        visit: &mut RowVisitor<'_>,
    ) -> StoreResult<()> {
        let prefix = self.shard_scan_prefix(shard_id);
        let rows = |part| -> StoreResult<_> {
            Ok(engine
                .prefix_scan(part, &prefix)?
                .map(|guard| guard.into_inner().map_err(StoreError::from)))
        };
        let merged = MergedRows {
            a: rows(Partition::Node)?.peekable(),
            b: rows(Partition::NodeHistory)?.peekable(),
        };
        for row in merged {
            let (key, value) = row?;
            // A copy of a temporal node's state is no node row.
            if is_node_copy(&value) {
                continue;
            }
            if visit(&key, &value)?.is_break() {
                break;
            }
        }
        Ok(())
    }

    fn written_in_flight(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_id: NodeId,
        version: Option<i64>,
    ) -> StoreResult<bool> {
        Ok(match version {
            None => txn.written_in_flight(Partition::Node, &encode_node_key(shard_id, node_id))?,
            Some(from) => txn.written_in_flight(
                Partition::NodeHistory,
                &encode_temporal_node_key(shard_id, node_id, from),
            )?,
        })
    }

    fn for_each_in_shard(
        &self,
        txn: &Transaction,
        shard_id: u16,
        visit: &mut dyn FnMut(NodeId, NodeRecord) -> StoreResult<()>,
    ) -> StoreResult<()> {
        // No budget to count to.
        let work = |_| Ok(());
        Self::for_each_stored_in_shard(txn, shard_id, work, |node_id, bytes, ()| {
            visit(node_id, Self::decode_record(bytes)?)
        })
    }

    fn scan_shard(
        &self,
        txn: &Transaction,
        shard_id: u16,
    ) -> StoreResult<Vec<(NodeId, NodeRecord)>> {
        // Non-temporal node keys are exactly 16 bytes (node:<shard:2><id:8>);
        // temporal keys add a :<vf:8> suffix making them 25 bytes. Filter
        // to the 16-byte form so callers don't have to disambiguate.
        let mut prefix = Vec::with_capacity(8);
        prefix.extend_from_slice(b"node:");
        prefix.extend_from_slice(&shard_id.to_be_bytes());
        prefix.push(b':');
        let mut out = Vec::new();
        for (key, value) in txn.base_prefix_scan(Partition::Node, &prefix)? {
            // 16-byte non-temporal keys only — skip temporal versions
            // (those have a trailing valid_from suffix) and copies of
            // temporal nodes' states.
            if key.len() != 16 || is_node_copy(&value) {
                continue;
            }
            let id_bytes: [u8; 8] = match key[8..16].try_into() {
                Ok(b) => b,
                Err(_) => continue,
            };
            let node_id = NodeId::from_raw(u64::from_be_bytes(id_bytes));
            out.push((node_id, Self::decode_record(&value)?));
        }
        Ok(out)
    }

    fn rows_page(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        after: Option<&[u8]>,
        limit: usize,
    ) -> StoreResult<RowPage> {
        let start = self.shard_scan_prefix(shard_id);
        // Exclusive end past every row key of the shard: a row key is at
        // most 25 bytes, the prefix 8.
        let mut end = start.clone();
        end.extend_from_slice(&[0xFF; 32]);
        let page = merge_pages(&[Partition::Node, Partition::NodeHistory], limit, |part| {
            Ok(txn.range_scan_paged(part, &start, &end, after, limit)?)
        })?;
        let mut rows = Vec::with_capacity(page.rows.len());
        for (key, value) in &page.rows {
            let owner = match decode_node_key(key) {
                Some((shard, id)) if shard == shard_id => EntryOwner::node(id.as_raw()),
                Some(_) => continue,
                None => match decode_temporal_node_key(key) {
                    Some((shard, id, valid_from)) if shard == shard_id => {
                        EntryOwner::version(id.as_raw(), valid_from)
                    }
                    _ => continue,
                },
            };
            rows.push((owner, Self::decode_record(value)?));
        }
        Ok(RowPage {
            rows,
            resume: page.last_key,
            exhausted: page.exhausted,
        })
    }

    fn row(
        &self,
        txn: &Transaction,
        shard_id: u16,
        owner: EntryOwner,
    ) -> StoreResult<Option<NodeRecord>> {
        let key = row_key(shard_id, owner);
        Self::ordinary(txn.read_untracked(Partition::of_node_row(&key), &key)?)
            .map(|bytes| Self::decode_record(&bytes))
            .transpose()
    }

    fn latest_row(
        &self,
        engine: &StorageEngine,
        shard_id: u16,
        owner: EntryOwner,
    ) -> StoreResult<Option<(NodeRecord, u64)>> {
        let key = row_key(shard_id, owner);
        engine
            .get_conditioned(Partition::of_node_row(&key), &key)?
            .filter(|(bytes, _)| !is_node_copy(bytes))
            .map(|(bytes, version)| Ok((Self::decode_record(&bytes)?, version)))
            .transpose()
    }

    fn expect_row_txn(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        owner: EntryOwner,
        version: Option<u64>,
    ) -> StoreResult<()> {
        let key = row_key(shard_id, owner);
        Ok(txn.expect_version(Partition::of_node_row(&key), &key, version)?)
    }

    fn expect_row_condition_txn(
        &self,
        txn: &mut Transaction,
        shard_id: u16,
        owner: EntryOwner,
        condition: Option<u64>,
    ) -> StoreResult<()> {
        let key = row_key(shard_id, owner);
        Ok(txn.expect_condition(Partition::of_node_row(&key), &key, condition)?)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests;
