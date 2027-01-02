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
use coordinode_core::schema::label_id::LabelId;
use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::node_deltas::NodeDeltas;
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
    /// key; `operand` is a pre-built `DocDelta::encode()` blob). It stays
    /// pending until the commit, every reader of the transaction applying it
    /// to the record it reads ([`LocalNodeStore::apply_own_deltas`]): the
    /// `SET n.path = x` / `REMOVE n.path` write path.
    /// `paid`, when given, pays for `operand` already
    /// ([`Transaction::push_paid_node_delta`]).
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
        paid: Option<coordinode_core::budget::MemoryCharge<'_>>,
    ) -> StoreResult<()>;

    /// The key prefix that matches every node row in a shard. The query layer
    /// uses it for a full-shard node scan without naming the key encoder.
    fn shard_scan_prefix(&self, shard_id: u16) -> Vec<u8>;

    /// The key prefix that matches every temporal version of one node id.
    fn version_prefix(&self, shard_id: u16, node_id: NodeId) -> Vec<u8>;

    /// The node rows under a store-built `prefix` (from
    /// [`Self::shard_scan_prefix`] / [`Self::version_prefix`]) as `txn` sees
    /// them, its own writes included, handed to `visit` one at a time in key
    /// order and never collected, each charged to `budget` while it is seen:
    /// the caller keeps, and pays for, what it retains.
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
    /// read queries and falls back to [`Self::prefix_for_each`] otherwise.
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

    /// [`Self::prefix_scan_paged_tracked`] with every row and every
    /// growth of the page paid by `held` before it is copied; the caller
    /// keeps `held` for as long as it keeps the page.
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
        held: &mut coordinode_core::budget::MemoryCharge<'_>,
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

    /// Stateless typed parallel read of the record `key` names. Decode while
    /// borrowing the selected storage value, without copying its serialized
    /// payload. `charge` pays for what the record holds past its own struct
    /// before it is decoded.
    fn read_record_at_snapshot(
        &self,
        engine: &StorageEngine,
        snapshot: Option<lsm_tree::SeqNo>,
        key: &crate::NodeRecordKey,
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Option<NodeRecord>>;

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
    /// snapshot at T, complete for any T still readable. In ascending order;
    /// `charge` pays for the list as it grows, and each write met counts one
    /// unit of its budget's work.
    fn written_since(
        &self,
        engine: &StorageEngine,
        shard_id: u16,
        since: u64,
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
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

/// `page` without the copies of temporal nodes' states, which are no node
/// rows. It still resumes after the last row read, a copy included.
fn node_rows<S: KeepRevision>(mut page: PagedScan<S>) -> PagedScan<S> {
    page.rows
        .retain(|(_, value)| !is_node_copy(S::value(value)));
    page
}

/// `revision` of the stored record at `node_key`, unless the transaction has
/// document `deltas` pending for it: the record they make has none yet.
fn revision_under<S: KeepRevision>(deltas: &NodeDeltas, node_key: &[u8], revision: S) -> S {
    if deltas.is_empty() || deltas.of(node_key).next().is_none() {
        revision
    } else {
        S::keep(|| UNKNOWN_REVISION)
    }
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

    /// Decode the stored record `bytes` under `charge`, which goes on holding
    /// the bound of its decode, no less than what the record holds past its own
    /// struct: for a reader that lets go of the record at once. One that keeps
    /// it [settles](Self::settle_record) for what it holds.
    ///
    /// # Errors
    ///
    /// The budget's refusal, before the decode, or a record that does not
    /// decode; the bound stays in `charge` then.
    pub fn decode_record_bounded(
        bytes: &[u8],
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<NodeRecord> {
        let (record, bound) = Self::decode_within(bytes, |bound| charge.grow(bound))?;
        debug_assert!(
            record.held_bytes() - core::mem::size_of::<NodeRecord>() as u64 <= bound,
            "a node record holds more than its decode bound of {bound}"
        );
        Ok(record)
    }

    /// The record `bytes` holds and its decode's bound, which `reserve` has
    /// taken before the decode.
    fn decode_within(
        bytes: &[u8],
        reserve: impl FnOnce(u64) -> Result<(), coordinode_core::budget::BudgetStop>,
    ) -> StoreResult<(NodeRecord, u64)> {
        let bound = NodeRecord::decode_bound(bytes).map_err(|e| StoreError::Decode {
            kind: "node record",
            message: format!("{e}"),
        })? as u64;
        reserve(bound)?;
        Ok((Self::decode_record(bytes)?, bound))
    }

    /// Return what `charge`, which pays for `record` alone, holds past what
    /// `record` does beside its own struct.
    ///
    /// # Errors
    ///
    /// [`StoreError::Invariant`] when the record holds more than was charged:
    /// a wrong bound, not memory to reserve after it was taken.
    pub fn settle_record(
        record: &NodeRecord,
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<()> {
        let held = record.held_bytes() - core::mem::size_of::<NodeRecord>() as u64;
        let paid = charge.bytes();
        if held > paid {
            return Err(StoreError::Invariant(format!(
                "a node record holds {held} bytes past the {paid} charged for it"
            )));
        }
        charge.shrink(paid - held);
        Ok(())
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
        let (record, bound) = Self::decode_within(bytes, reserve)?;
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
            visit(key, value, revision_under(txn.node_deltas(), key, revision))
        })
    }

    /// The page [`NodeStore::prefix_scan_paged_charged`] reads, its rows
    /// holding what `S` keeps of their revisions.
    ///
    /// # Errors
    ///
    /// As [`NodeStore::prefix_scan_paged_charged`].
    pub fn prefix_scan_paged_records<S: KeepRevision>(
        txn: &mut Transaction,
        prefix: &[u8],
        start_after: Option<&[u8]>,
        limit: usize,
        held: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<PagedScan<S>> {
        let parts = row_partitions(prefix);
        let page = txn.prefix_scan_paged_charged(parts, prefix, start_after, limit, held)?;
        let mut page = node_rows(page);
        let deltas = txn.node_deltas();
        if !deltas.is_empty() {
            for (key, paged) in &mut page.rows {
                // Told anew only for a record with changes pending, of which a
                // page of a writing statement has few.
                if deltas.of(key).next().is_some() {
                    *paged = S::keep(|| UNKNOWN_REVISION).page(S::value(paged));
                }
            }
        }
        Ok(page)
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
        Self::for_each_record_of(
            txn,
            shard_id,
            node_ids,
            Some(budget),
            |slot, key, record| {
                if let Some((bytes, revision)) = record {
                    let mut record = Self::decode_record_charged(bytes, &mut charge)?;
                    Self::apply_own_deltas(txn.node_deltas(), key, &mut record, &mut charge)?;
                    records[slot] = Some(keep(record, revision));
                }
                Ok::<(), StoreError>(())
            },
        )?;
        Ok((records, charge))
    }

    /// [`NodeStore::read_record_at_snapshot`] with what `S` keeps of the
    /// record's revision; one read without a snapshot names none.
    ///
    /// # Errors
    ///
    /// As [`NodeStore::read_record_at_snapshot`].
    pub fn read_revised_at_snapshot<S: KeepRevision>(
        engine: &StorageEngine,
        snapshot: Option<lsm_tree::SeqNo>,
        key: &crate::NodeRecordKey,
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Option<(NodeRecord, S)>> {
        let (part, key) = &key.at;
        let mut decode = |record: Option<(&[u8], S)>| {
            record
                .filter(|(bytes, _)| !is_node_copy(bytes))
                .map(|(bytes, revision)| {
                    Ok((Self::decode_record_charged(bytes, charge)?, revision))
                })
                .transpose()
        };
        match snapshot {
            Some(snap) => engine.with_snapshot_record(&snap, *part, key, |record| {
                decode(record.map(|(bytes, revision)| (bytes, S::keep(|| revision))))
            })?,
            None => {
                let bytes = engine.get(*part, key)?;
                decode(
                    bytes
                        .as_deref()
                        .map(|bytes| (bytes, S::keep(|| UNKNOWN_REVISION))),
                )
            }
        }
    }

    /// Visit every node record of shard `shard_id` as `txn` sees them, its own
    /// writes included, handing `visit` its id, its key and its stored bytes
    /// where they are held, never copied: a reader under a budget charges them
    /// first, and the record before it decodes it with
    /// [`Self::decode_record_charged`]. The document deltas pending for a
    /// record are for `visit` to apply to it ([`Self::apply_own_deltas`]).
    /// `work` is told of each row read, and stops the scan with what it fails
    /// with. Beside the bytes comes what `S` keeps of the revision of the
    /// record as the transaction sees it: none once it has deltas pending.
    ///
    /// # Errors
    ///
    /// A storage failure, or the first error of `work` or `visit`.
    pub fn for_each_stored_in_shard<S: KeepRevision, E>(
        txn: &Transaction,
        shard_id: u16,
        work: impl FnMut(u64) -> Result<(), coordinode_core::budget::BudgetStop>,
        mut visit: impl FnMut(NodeId, &[u8], &[u8], S) -> Result<(), E>,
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
                Some((_, id)) if !is_node_copy(value) => {
                    let revision = revision_under(txn.node_deltas(), key, revision);
                    visit(id, key, value, revision)
                }
                _ => Ok(()),
            }
        })
    }

    /// Read the records of `node_ids` in one batch, handing `each` the index
    /// of every id with its key and its stored bytes where the store holds them,
    /// never copied, or `None` for one without a record of its own: once per
    /// id, in the order of `node_ids`. The document deltas pending for a
    /// record are for `each` to apply to it ([`Self::apply_own_deltas`]). A
    /// reader that needs one record at a time decodes and lets go of each there. Under `budget`, the keys and what the read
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
        mut each: impl FnMut(usize, &[u8], Option<&[u8]>) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<coordinode_storage::error::StorageError>
            + From<coordinode_core::budget::BudgetStop>,
    {
        Self::for_each_record_of(txn, shard_id, node_ids, budget, |slot, key, record| {
            each(slot, key, record.map(|(bytes, ())| bytes))
        })
    }

    /// [`Self::for_each_stored_of`] handing `each` what `S` keeps of every
    /// record's revision beside its bytes, none for one with document deltas
    /// pending.
    ///
    /// # Errors
    ///
    /// As [`Self::for_each_stored_of`].
    pub fn for_each_record_of<S: KeepRevision, E>(
        txn: &Transaction,
        shard_id: u16,
        node_ids: &[NodeId],
        budget: Option<&coordinode_core::budget::QueryBudget>,
        mut each: impl FnMut(usize, &[u8], Option<(&[u8], S)>) -> Result<(), E>,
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
            let key = key_refs[slot];
            // A copy of a temporal node's state is no node record.
            let record = record
                .filter(|(bytes, _)| !is_node_copy(bytes))
                .map(|(bytes, kept)| (bytes, revision_under(txn.node_deltas(), key, kept)));
            each(slot, key, record)
        })
    }

    /// `bytes` as a node record read, a copy of a temporal node's state
    /// read as no record.
    fn ordinary<B: AsRef<[u8]>>(bytes: Option<B>) -> Option<B> {
        bytes.filter(|b| !is_node_copy(b.as_ref()))
    }

    fn not_encoded(e: impl core::fmt::Display) -> StoreError {
        StoreError::Decode {
            kind: "node record",
            message: format!("encode: {e}"),
        }
    }

    /// Stage `record` at `key` of `part`, its encoding paid for before it is
    /// made.
    fn put_record(
        txn: &mut Transaction,
        part: Partition,
        key: &[u8],
        record: &NodeRecord,
    ) -> StoreResult<()> {
        let failed = Self::not_encoded;
        let sorting = record.sorting_bytes();
        let budget = if sorting > 0 {
            txn.write_budget()
        } else {
            None
        };
        let _sorting = match &budget {
            Some(budget) => Some(budget.reserve(sorting as u64)?),
            None => None,
        };
        let len = record.encoded_len().map_err(failed)?;
        txn.put_encoded(part, key, len, |len| {
            record.to_msgpack_sized(len).map_err(failed)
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
    /// assertion read counts one unit of work of `page`'s budget, and a large
    /// state more. `page` pays for the nodes returned: the caller keeps it for as
    /// long as it keeps them.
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
        page: &mut coordinode_core::budget::MemoryCharge<'_>,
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
        let budget = page.budget();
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
            // Held only to see its type.
            let mut held = budget.empty_charge();
            if let history::Asserted::State(_, record) = reader.resolve(
                shard_id,
                id.node_id,
                id.valid_from,
                id.commit,
                &value,
                &mut held,
            )? {
                budget.work(held.bytes() >> 10)?;
                if record.primary_label() == Some(label) {
                    if found.capacity() == 0 {
                        page.grow((limit * core::mem::size_of::<NodeId>()) as u64)?;
                        found.reserve_exact(limit);
                    }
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
                let mut held = budget.empty_charge();
                match blocks.resolve(
                    assertion.shard_id,
                    assertion.node_id,
                    assertion.valid_from,
                    assertion.commit,
                    value,
                    &mut held,
                )? {
                    history::Asserted::State(bounds, record) => {
                        // A state is handed on encoded, as stored.
                        budget.work(1)?;
                        held.grow(record.sorting_bytes() as u64)?;
                        let len = record.encoded_len().map_err(Self::not_encoded)?;
                        held.grow(len as u64)?;
                        let encoded = record.to_msgpack_sized(len).map_err(Self::not_encoded)?;
                        visit(assertion.node_id, assertion.valid_from, bounds, &encoded)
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
        if txn.node_deltas().of(node_key).next().is_none() {
            return Ok(());
        }
        // The record is held beside what the transaction stages, on the budget
        // that pays for that.
        let budget = txn.write_budget();
        let mut held = budget.as_deref().map(|budget| budget.empty_charge());
        let Some((record, _)) = Self::post_state(txn, node_key, held.as_mut())? else {
            return Ok(());
        };
        txn.drop_node_deltas(node_key);
        Self::put_record(txn, Partition::Node, node_key, &record)
    }

    /// The record at `node_key`, a node's own or a version of a temporal
    /// one, as the transaction sees it, its pending document deltas applied
    /// ([`Self::materialize_pending_deltas`]). It is decoded where its bytes
    /// are held, and `charge` pays for what it holds past its own struct
    /// before that exists.
    ///
    /// # Errors
    ///
    /// A storage failure, the budget's refusal, or a record or delta that
    /// does not decode.
    pub fn read_charged(
        txn: &mut Transaction,
        node_key: &[u8],
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Option<NodeRecord>> {
        let read = Self::read_revised(txn, node_key, charge)?;
        Ok(read.map(|(record, ())| record))
    }

    /// [`Self::read_charged`] with what `S` keeps of the record's revision: one
    /// the transaction itself wrote has none yet.
    ///
    /// # Errors
    ///
    /// As [`Self::read_charged`].
    pub fn read_revised<S: KeepRevision>(
        txn: &mut Transaction,
        node_key: &[u8],
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Option<(NodeRecord, S)>> {
        Self::materialize_pending_deltas(txn, node_key)?;
        let part = Partition::of_node_row(node_key);
        txn.read_record_with(part, node_key, |record| {
            record
                .filter(|(bytes, _)| !is_node_copy(bytes))
                .map(|(bytes, revision)| {
                    Ok((Self::decode_record_charged(bytes, charge)?, revision))
                })
                .transpose()
        })?
    }

    /// [`Self::read_charged`] without the document deltas the transaction has
    /// pending for the record, which stay pending: for a reader between the
    /// changes of one statement.
    ///
    /// # Errors
    ///
    /// As [`Self::read_charged`].
    pub fn peek_charged(
        txn: &Transaction,
        node_key: &[u8],
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Option<NodeRecord>> {
        let read = Self::decode_at(txn, node_key, Some(charge))?;
        Ok(read.map(|(record, _)| record))
    }

    /// Whether `txn` itself wrote the record at `node_key`.
    pub fn is_written_by(txn: &Transaction, node_key: &[u8]) -> bool {
        let written = txn.buffered(Partition::of_node_row(node_key), node_key);
        matches!(written, Some(Some(_)))
    }

    /// Whether `txn` itself deletes the record at `node_key`. Nothing stored
    /// is read.
    pub fn is_deleted_by(txn: &Transaction, node_key: &[u8]) -> bool {
        let written = txn.buffered(Partition::of_node_row(node_key), node_key);
        matches!(written, Some(None))
    }

    /// The labels the record at `node_key` stores, as the transaction sees
    /// it; `None` when there is no record. No property is decoded or copied,
    /// and pending document deltas, which change no label, stay pending.
    /// `charge` pays for the list before it is made, and has to be kept while
    /// it lives.
    ///
    /// # Errors
    ///
    /// A storage failure, the budget's refusal, or a record whose labels do
    /// not decode.
    pub fn labels_at(
        txn: &Transaction,
        node_key: &[u8],
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Option<Vec<LabelId>>> {
        txn.read_with(Partition::of_node_row(node_key), node_key, |bytes| {
            Self::ordinary(bytes)
                .map(|bytes| Self::labels_charged(bytes, charge))
                .transpose()
        })?
    }

    /// The labels the node record `bytes` stores, paid by `charge` first.
    fn labels_charged(
        bytes: &[u8],
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Vec<LabelId>> {
        coordinode_storage::engine::merge::node_labels_charged(bytes, charge)
            .map_err(Self::unread_record)
    }

    /// A node record that could not be read, or the refusal of the budget to.
    fn unread_record(e: coordinode_storage::engine::merge::DeltaOperandError) -> StoreError {
        use coordinode_storage::engine::merge::DeltaOperandError;
        match e {
            DeltaOperandError::Budget(stop) => StoreError::Budget(stop),
            e => StoreError::Decode {
                kind: "node record",
                message: e.to_string(),
            },
        }
    }

    /// The record at `node_key` as the transaction leaves it, its labels and
    /// of its properties only `fields` and the undeclared `names`: the others
    /// are passed over where they lie, whatever their size. Pending document
    /// deltas are applied and stay pending. `charge` pays for what the record
    /// holds past its own struct before it is made.
    ///
    /// # Errors
    ///
    /// As [`Self::peek_charged`].
    pub fn project_charged(
        txn: &Transaction,
        node_key: &[u8],
        (fields, names): (&[u32], &[&str]),
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Option<NodeRecord>> {
        txn.read_with(Partition::of_node_row(node_key), node_key, |bytes| {
            let Some(bytes) = Self::ordinary(bytes) else {
                return Ok(None);
            };
            let labels = Self::labels_charged(bytes, charge)?;
            let deltas = Some(txn.node_deltas());
            Self::project_read((node_key, bytes), labels, deltas, (fields, names), charge).map(Some)
        })?
    }

    /// [`Self::project_charged`] of a record its reader holds the bytes of:
    /// `row` is its key and them, as the transaction sees them before
    /// `deltas`, the document changes it has pending, those of other records
    /// among them. `labels` are the ones the record stores, which `charge`
    /// pays for already.
    ///
    /// # Errors
    ///
    /// The budget's refusal, or a record or delta that does not decode.
    pub fn project_read(
        (node_key, bytes): (&[u8], &[u8]),
        labels: Vec<LabelId>,
        deltas: Option<&NodeDeltas>,
        (fields, names): (&[u32], &[&str]),
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<NodeRecord> {
        let own = deltas.into_iter().flat_map(|deltas| deltas.of(node_key));
        let mut record = coordinode_storage::engine::merge::project_node_charged(
            bytes,
            own,
            (fields, names),
            charge,
        )
        .map_err(Self::unread_record)?;
        record.labels = labels;
        Ok(record)
    }

    /// The record at `node_key` as stored or buffered with its size there,
    /// decoded where its bytes are held, what `charge` pays for when given.
    fn decode_at(
        txn: &Transaction,
        node_key: &[u8],
        charge: Option<&mut coordinode_core::budget::MemoryCharge<'_>>,
    ) -> StoreResult<Option<(NodeRecord, usize)>> {
        txn.read_with(Partition::of_node_row(node_key), node_key, |bytes| {
            let Some(bytes) = Self::ordinary(bytes) else {
                return Ok(None);
            };
            let record = match charge {
                Some(charge) => Self::decode_record_charged(bytes, charge)?,
                None => Self::decode_record(bytes)?,
            };
            Ok(Some((record, bytes.len())))
        })?
    }

    /// The record at `node_key` as the transaction leaves it: its buffered
    /// or stored record with the transaction's pending document deltas
    /// applied, staging nothing, so a writer that changes the record with
    /// deltas can read it between them without folding them into a whole
    /// write. `None` for a record the transaction deletes or that does not
    /// exist and has no pending deltas.
    ///
    /// Also returns the size of the stored or buffered record the deltas
    /// apply to, which tells a writer whether rewriting the record whole is
    /// cheap. `charge`, when given, pays for what the record holds past its
    /// own struct, and for the deltas while they are applied, before either
    /// exists.
    ///
    /// # Errors
    ///
    /// A storage failure, the budget's refusal, or a record or delta that
    /// does not decode.
    pub fn post_state(
        txn: &Transaction,
        node_key: &[u8],
        mut charge: Option<&mut coordinode_core::budget::MemoryCharge<'_>>,
    ) -> StoreResult<Option<(NodeRecord, usize)>> {
        let base = Self::decode_at(txn, node_key, charge.as_deref_mut())?;
        let (mut record, size) = match base {
            Some(base) => base,
            None if txn.node_deltas().of(node_key).next().is_none() => return Ok(None),
            None => (NodeRecord::with_labels(Vec::new()), 0),
        };
        match charge {
            Some(charge) => {
                Self::apply_own_deltas(txn.node_deltas(), node_key, &mut record, charge)?
            }
            None => Self::apply_own_deltas_unpaid(txn.node_deltas(), node_key, &mut record)?,
        }
        Ok(Some((record, size)))
    }

    /// Apply to `record`, decoded from the row at `node_key` as a transaction
    /// sees it, the document deltas that transaction has pending for it among
    /// its `deltas`, in the order they were staged: the record a reader of
    /// the transaction sees. The deltas stay pending, and those of other
    /// records are not looked at. `charge` pays for what `record` holds past
    /// its own struct, before and after, and for the deltas while they are
    /// applied, before any of it exists.
    ///
    /// # Errors
    ///
    /// The budget's refusal, or a delta that does not decode; `record` is not
    /// to be used then.
    pub fn apply_own_deltas(
        deltas: &NodeDeltas,
        node_key: &[u8],
        record: &mut NodeRecord,
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<()> {
        if deltas.is_empty() {
            return Ok(());
        }
        let own = deltas.of(node_key);
        if own.clone().next().is_none() {
            return Ok(());
        }
        Self::apply_pending_charged(record, own, charge)
    }

    /// [`Self::apply_own_deltas`] for a reader without a budget.
    fn apply_own_deltas_unpaid(
        deltas: &NodeDeltas,
        node_key: &[u8],
        record: &mut NodeRecord,
    ) -> StoreResult<()> {
        if deltas.is_empty() {
            return Ok(());
        }
        let unlimited = coordinode_core::budget::QueryBudget::new(u64::MAX);
        let heap = record.held_bytes() - core::mem::size_of::<NodeRecord>() as u64;
        let mut charge = unlimited.reserve(heap)?;
        Self::apply_own_deltas(deltas, node_key, record, &mut charge)
    }

    /// Apply the document deltas `operands` encode to `record`, what they add
    /// to it paid by `charge`, which pays for the rest of it already.
    fn apply_pending_charged<'o>(
        record: &mut NodeRecord,
        operands: impl Iterator<Item = &'o [u8]>,
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<()> {
        use coordinode_storage::engine::merge::{
            DeltaOperandError, apply_doc_deltas_charged, decode_delta_operands,
        };
        // The deltas, until they are applied.
        let mut held = charge.empty_like();
        let deltas = decode_delta_operands(operands, &mut held).map_err(|e| match e {
            DeltaOperandError::Budget(stop) => StoreError::Budget(stop),
            e => StoreError::Decode {
                kind: "document delta",
                message: e.to_string(),
            },
        })?;
        apply_doc_deltas_charged(record, &deltas, charge)?;
        Ok(())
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
        let Some((mut record, _)) = Self::decode_at(txn, &key, None)? else {
            return Ok(None);
        };
        Self::apply_own_deltas_unpaid(txn.node_deltas(), &key, &mut record)?;
        Ok(Some(record))
    }

    fn get_many(
        &self,
        txn: &Transaction,
        shard_id: u16,
        node_ids: &[NodeId],
    ) -> StoreResult<Vec<Option<NodeRecord>>> {
        let mut records = no_records(node_ids.len());
        Self::for_each_stored_of(txn, shard_id, node_ids, None, |slot, key, bytes| {
            if let Some(bytes) = bytes {
                let mut record = Self::decode_record(bytes)?;
                Self::apply_own_deltas_unpaid(txn.node_deltas(), key, &mut record)?;
                records[slot] = Some(record);
            }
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
            history::Assertion::Removed,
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
        // The labels the record replaces route the write to the subscribers
        // of those it gains or loses: bound here once, unless the writer
        // bound them already from its own read.
        txn.note_node_basis(&key, None)?;
        Self::put_record(txn, Partition::Node, &key, record)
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
        paid: Option<coordinode_core::budget::MemoryCharge<'_>>,
    ) -> StoreResult<()> {
        let key = encode_node_key(shard_id, node_id);
        match paid {
            Some(paid) => txn.push_paid_node_delta(key, operand, paid)?,
            None => txn.push_node_delta(key, operand)?,
        }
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
        let parts = row_partitions(prefix);
        let page = txn.prefix_scan_paged(parts, prefix, start_after, limit)?;
        Ok(node_rows(page))
    }

    fn prefix_scan_paged_charged(
        &self,
        txn: &mut Transaction,
        prefix: &[u8],
        start_after: Option<&[u8]>,
        limit: usize,
        held: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<PagedScan> {
        Self::prefix_scan_paged_records(txn, prefix, start_after, limit, held)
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
        // The canonical history keeps the version's whole state as this
        // commit leaves it, under the commit: a later commit stating the same
        // version adds its own assertion beside this one.
        history::stage(
            txn,
            shard_id,
            node_id,
            valid_from_ms,
            history::Assertion::State(bounds, record),
            layout,
        )?;
        // As for a non-temporal record: the version's labels before. The
        // version's entry in the timeline holds its state as now known.
        txn.note_node_basis(&key, None)?;
        Self::put_record(txn, Partition::NodeHistory, &key, record)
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
        key: &crate::NodeRecordKey,
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Option<NodeRecord>> {
        let read = Self::read_revised_at_snapshot(engine, snapshot, key, charge)?;
        Ok(read.map(|(record, ())| record))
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
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> StoreResult<Vec<NodeId>> {
        // A temporal node's versions each have a key of their own: a write to
        // any of them changes the node.
        let mut nodes: Vec<NodeId> = Vec::new();
        let mut work = coordinode_core::budget::BatchedWork::new(charge.budget());
        for part in [Partition::Node, Partition::NodeHistory] {
            engine.for_each_key_changed_since(part, since, |key| -> StoreResult<()> {
                work.add(1)?;
                match coordinode_core::graph::node::decode_written_node(key) {
                    // The versions of one node come one after the other.
                    Some((shard, id)) if shard == shard_id && nodes.last() != Some(&id) => {
                        coordinode_core::budget::push_charged(&mut nodes, id, charge)?;
                    }
                    _ => {}
                }
                Ok(())
            })?;
        }
        work.finish()?;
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
        Self::for_each_stored_in_shard(txn, shard_id, work, |node_id, key, bytes, ()| {
            let mut record = Self::decode_record(bytes)?;
            Self::apply_own_deltas_unpaid(txn.node_deltas(), key, &mut record)?;
            visit(node_id, record)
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
        let parts = &[Partition::Node, Partition::NodeHistory];
        let page = node_rows(txn.range_scan_paged(parts, &start, &end, after, limit)?);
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
