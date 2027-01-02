//! CoordiNode LSM storage engine — the core KV layer for CoordiNode.
//!
//! Each logical partition maps to an `lsm_tree::AnyTree` (Tree or BlobTree)
//! opened with a shared `SharedSequenceNumberGenerator`. All trees share one
//! `lsm_tree::Cache` instance and the same seqno counter, ensuring
//! cross-partition monotonic ordering for MVCC reads.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64};
use std::sync::{Arc, Mutex};

use coordinode_core::txn::proposal::Mutation;
use coordinode_core::txn::write_concern::{Journal, WriteConcern};
use lsm_tree::AbstractTree;
use tracing::info;

use super::{MAX_DERIVED_EFFECTS, SeekableStorageIter, StorageIter};
use crate::cache::access::AccessTracker;
use crate::cache::tiered::TieredCache;
use crate::engine::batch::WriteBatch;
use crate::engine::closed_sets;
use crate::engine::compaction::CompactionScheduler;
use crate::engine::config::EndpointConfig;
use crate::engine::config::{FlushPolicy, StorageConfig};
use crate::engine::coordinator::{LocalMultiModalCoordinator, SnapshotPin};
use crate::engine::coverage::{self, Coverage, Domain, TreeCoverage};
use crate::engine::flush::FlushManager;
use crate::engine::open_sets::{OpenSets, SetTrees};
use crate::engine::oplog_journal::{
    EmbeddedOplog, OplogJournalConfig, apply_oplog_ops_at, op_partition,
};
use crate::engine::partition::Partition;
use crate::engine::rebuild::{self, Rebuild, RebuildExtent, RebuildRefusal, RetainedJournal};
use crate::engine::routing::PartitionRouting;
use crate::engine::scope::{NamespaceId, Scope, TreeId};
use crate::error::{StorageError, StorageResult};
use crate::oplog::entry::{OplogEntry, OplogOp};

/// Members one write added to an adjacency list
/// ([`StorageEngine::adjacency_added_since`]).
pub(crate) struct AddedMembers {
    /// The list's key.
    pub(crate) key: Vec<u8>,
    /// The nodes added.
    pub(crate) members: Vec<u64>,
    /// The commit that added them.
    pub(crate) commit_ts: u64,
}

/// Newtype wrapper that bridges coordinode-core's `TimestampOracle` to
/// lsm-tree's `SequenceNumberGenerator` trait. Makes every write's LSM
/// seqno equal to the HLC timestamp for native MVCC.
#[derive(Debug)]
pub struct OracleSeqnoGenerator(
    pub std::sync::Arc<coordinode_core::txn::timestamp::TimestampOracle>,
);

/// A retention window in seqno units. Seqnos are HLC microseconds, so the
/// conversion is exact up to `u64::MAX` µs (~584,942 years); anything larger
/// saturates to "retain forever", the only sensible reading of such a window.
fn retention_window_to_us(window: std::time::Duration) -> u64 {
    u64::try_from(window.as_micros()).unwrap_or(u64::MAX)
}

impl lsm_tree::SequenceNumberGenerator for OracleSeqnoGenerator {
    fn next(&self) -> lsm_tree::SeqNo {
        self.0.next().as_raw()
    }

    fn get(&self) -> lsm_tree::SeqNo {
        // TimestampOracle::next() returns the NEW value (post-increment),
        // so current() == last_written_seqno. The LSM seqno_filter uses
        // strict `<`, meaning reads at snapshot S see seqnos < S. To include
        // the last write in reads, we must return current() + 1 — matching
        // SequenceNumberCounter::get() semantics where get() is always
        // strictly greater than the last value returned by next().
        self.0.current().as_raw() + 1
    }

    fn set(&self, value: lsm_tree::SeqNo) {
        self.0
            .advance_to(coordinode_core::txn::timestamp::Timestamp::from_raw(value));
    }

    fn fetch_max(&self, value: lsm_tree::SeqNo) {
        self.0
            .advance_to(coordinode_core::txn::timestamp::Timestamp::from_raw(value));
    }
}

/// How many times [`StorageEngine::changed_keys_since`] walked a partition
/// rather than answer from its highest write.
#[cfg(any(test, feature = "test-faults"))]
pub static CHANGE_SCANS: AtomicU64 = AtomicU64::new(0);

/// A test hook run with a partition once a checkpoint has pinned its tree.
#[cfg(test)]
pub(crate) type TreePinnedHook = Box<dyn FnMut(Partition) + Send>;

/// How long a rebuild from a checkpoint waits, in milliseconds, for the
/// operations holding the set of trees to finish before it is refused and
/// tried again later.
const REBUILD_TREE_SET_WAIT_MS: u64 = 30_000;
/// [`REBUILD_TREE_SET_WAIT_MS`] as a duration.
const REBUILD_TREE_SET_WAIT: std::time::Duration =
    std::time::Duration::from_millis(REBUILD_TREE_SET_WAIT_MS);

/// How long a change cursor taken at the end of the journal waits for the
/// entries before the last one applied to finish applying.
pub const CURSOR_APPLY_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// One deployment's store: the system set of trees and every namespace's
/// set, with what they share (the sequence line, the log or journal, the
/// block cache, the flush and compaction pools, the maintenance budget and
/// the endpoints' footprints).
///
/// It reads and writes no namespace's data itself: that goes through a
/// [`StorageEngine`] bound to one namespace, which reaches everything here
/// besides. Applying a logged unit routes each row to the namespace its
/// unit names.
///
/// # Drop ordering
///
/// Fields are dropped in declaration order:
/// 1. `flush_manager` — stops flush workers before trees are touched
/// 2. `compaction_scheduler` — stops compaction workers before trees drop
/// 3. `trees` — AnyTree handles released last
pub struct Deployment {
    /// Background flush worker pool. Dropped first (before trees) to ensure
    /// worker threads are joined before the tree Arc refs are released.
    flush_manager: Option<FlushManager>,
    /// Background compaction worker pool. Dropped second (after flush, before trees).
    compaction_scheduler: Option<CompactionScheduler>,
    /// Layer-3 multi-partition coordinator: owns the partition tree map,
    /// shared seqno generator, block cache, and MVCC GC watermark. Every
    /// partition-keyed read/write delegates here. See
    /// [`crate::engine::coordinator`].
    coordinator: LocalMultiModalCoordinator,
    /// Invariant claims of the attempts running against this engine. Shared
    /// by every transaction, because a condition is only protected if the
    /// attempt that would break it is looking at the same table.
    claim_registry: Arc<crate::engine::claims::ClaimRegistry>,
    /// Counts the schema changes this process has applied. A claim carries the
    /// value it read, so a predicate evaluated before a definition changed is
    /// not taken as evidence about the graph after it.
    ///
    /// Process-local on purpose: it is only ever compared between attempts
    /// running at the same time, and no attempt outlives the process. Giving
    /// it durable identity would buy nothing and cost a write on every DDL.
    schema_generation: AtomicU64,
    /// The trees under repair, and of them those whose repair runs now. A
    /// tree is under repair from before the first destructive step until the
    /// repaired tree is installed; a repair that fails leaves it so, with its
    /// intent on disk, until a repair of the tree finishes. A running repair
    /// is held by its [`PartitionRepair`]: a second one of the same tree is
    /// refused while it runs. Read by a cut's page, a capture and a flush,
    /// never per key; shared with the flush workers. no-std: spin::Mutex
    repairs: Arc<parking_lot::Mutex<RepairMarks>>,
    /// The trees [`Self::owe_rebuild`] recorded as damaged and nothing has
    /// rebuilt whole since. Their record on disk is the same file a repair
    /// of theirs records itself in, so a repair of some ranges only, which
    /// answers for no more, tells by this that the file is not its own to
    /// remove. Held across the writing and the removal of the file, by
    /// repairs alone. no-std: spin::Mutex
    found_damaged: parking_lot::Mutex<rustc_hash::FxHashSet<TreeId>>,
    /// Held while a metadata command is decided and applied, so each decision
    /// reads every earlier one; on the journalled path it also spans the
    /// journal append, which makes the decisions' order the journal's order.
    /// Field dictionary reads and snapshot installs take it too, so a reader
    /// never sees a binding's two records half written.
    metadata_decisions: parking_lot::Mutex<()>,
    /// Held, per issuer stripe, while an operation command is decided and
    /// applied (and, on the journalled path, journalled), so a decision about
    /// an operation reads every earlier one about it. Separate from
    /// `metadata_decisions`: client writes of different issuers decide in
    /// parallel and never hold off dictionary reads.
    operation_decisions: crate::engine::operations::DecisionLocks,
    /// Held shared while a unit's principal is checked and the unit applied
    /// (and, on the journalled path, journalled), and exclusively while a
    /// change to the grant catalog is decided and applied: a write is checked
    /// against every grant change applied before it and none after, on a
    /// path whose commits are not ordered by one log. Units with no principal
    /// do not take it.
    access_decisions: parking_lot::RwLock<()>,
    /// Counts changes to the field dictionary this process has seen applied
    /// or installed. A view of the dictionary taken at one value covers every
    /// binding applied before it, so a reader compares it once per query.
    field_dictionary_generation: AtomicU64,
    /// Counts the dictionary changes that can bind ids below the frontier
    /// (adopted bindings, installed snapshots): a view extended only above
    /// its frontier stays correct while this holds still.
    field_dictionary_epoch: AtomicU64,
    /// Commits admitted here and not yet applied. Validation reads committed
    /// state, which is exactly what these are not part of yet, so they are
    /// consulted beside it.
    pending_commits: Arc<crate::engine::pending::PendingCommits>,
    /// The closed bound of the Raft log applied here: every commit timestamp
    /// below it is in an entry applied on this node. `0` while no entry
    /// carrying one has applied. Mirrors the ledger's head record.
    closure_frontier: AtomicU64,
    /// The highest commit timestamp of a committed Raft entry whose effects
    /// may be visible here: raised before an entry's first write lands, so a
    /// read that sees a write is never ahead of it. `0` before any. Every
    /// such commit is in the log, so a closed bound reaches it once the
    /// leader covers it; it says nothing about the apply having finished.
    raft_effects_ceiling: AtomicU64,
    /// The closed bound and the commit ceilings of the Raft log applied
    /// here, as its head and breakpoint records hold them in the Schema
    /// tree's reserved namespace; see [`Self::commit_ceiling_through`].
    // no-std: spin::Mutex; held for one update or one search.
    closure: parking_lot::Mutex<ClosureState>,
    /// Each partition's memtable flush threshold, taken again when a hard
    /// limit or reserve changes.
    flush_thresholds: Arc<crate::engine::flush::FlushThresholds>,
    /// How many breakpoint records the ledger holds, readable without the
    /// `closure` lock; `NO_CLOSURE_LEDGER` while the store holds none.
    /// Mirrors the ledger in `closure`.
    closure_held: AtomicU64,
    /// How long a snapshot waits for those commits before stepping behind
    /// them. Runtime-settable: it trades read latency against freshness, and
    /// which side a deployment wants is not known at compile time.
    snapshot_wait: std::sync::atomic::AtomicU64,
    /// The shard whose node rows this engine holds, for the one lookup inside
    /// the engine that starts from a node id rather than a key. Settable at
    /// runtime because the layer that knows it is built after the engine.
    node_shard: std::sync::atomic::AtomicU16,
    flush_policy: FlushPolicy,
    /// The operator's oplog settings, shared by the embedded journal and the
    /// Raft log opened over this engine.
    oplog_config: OplogJournalConfig,
    /// Optional tiered block cache (DRAM → NVMe → SSD cascade).
    tiered_cache: Option<TieredCache>,
    /// Per-key access tracker for cache eviction and heat map.
    access_tracker: AccessTracker,
    /// Root data directory — exposed so subsystems (e.g. Raft oplog) can
    /// derive their own sub-directories without re-reading the config.
    data_dir: PathBuf,
    /// The filesystem every tree writes through, whose device caches a
    /// durable flush empties under each endpoint.
    fs: Arc<dyn lsm_tree::fs::Fs>,
    /// How the trees sync their files: under a barrier a flush is ordered,
    /// and durable once the device caches are flushed.
    tree_sync: lsm_tree::fs::SyncMode,
    /// The version of the deployment tree whose blocks the open verified
    /// before it read the tree, when it did.
    deployment_verified: Option<u64>,
    /// The deployment tree is owed a rebuild (begun here, or cut short before
    /// this open): the closure ledger in memory is not the tree's, so no
    /// commit ceiling is answered until the rebuild installs one.
    ledger_owed: std::sync::atomic::AtomicBool,
    /// The log position from which the trees replaced last can serve a view
    /// with the others, once [`Self::serve_replaced_trees`] runs there;
    /// `u64::MAX` when they do, and the value just below it while one of them
    /// waits for a rebuild. No view is settled before.
    trees_owed_at: std::sync::atomic::AtomicU64,
    /// What keeps new views below a snapshot install under way
    /// ([`Self::begin_install`]).
    pub(super) install_hold: crate::engine::install_room::InstallHold,
    /// The budget every compaction of every tree and the scrub read and
    /// write under, retuned live (see [`Self::set_maintenance_rate`]).
    maintenance: Arc<lsm_tree::rate_limiter::RateLimiter>,
    /// The rate client writes are held to while a partition is past its
    /// slowdown threshold (see [`Self::set_write_slowdown_rate`]).
    write_slowdown: Arc<lsm_tree::rate_limiter::RateLimiter>,
    /// Wakes the compaction monitor: a flush the engine runs itself adds
    /// tables, as the flush manager's do.
    compaction_wake: Arc<coordinode_core::txn::wake::Wake>,
    /// Configured endpoints — cloned from `StorageConfig.endpoints` at
    /// open time so subsystems (WAL/oplog placement, tier routing,
    /// hard-limit enforcement) can resolve target endpoints without
    /// retaining a reference to the original config.
    endpoints: Vec<crate::engine::config::EndpointConfig>,
    /// Per-endpoint capacity tracker — atomic `used_bytes` snapshots,
    /// hard-limit thresholds, `is_writable` gating flag. Populated at
    /// engine open from the endpoint config; refreshed by the
    /// background scanner.
    capacity: Arc<crate::engine::capacity::CapacityTracker>,
    /// Background scanner that periodically re-runs
    /// `refresh_capacity()`. `None` only when capacity tracking is
    /// disabled (every endpoint has `hard_limit_bytes == 0`) or when
    /// the engine is in an in-memory test mode that opts out — the
    /// default path always spawns it. Drop order: scanner is dropped
    /// before `trees` (declared earlier in the struct) so the thread
    /// stops accessing tree handles before they are released.
    capacity_scanner: Option<crate::engine::capacity::CapacityScanner>,
    /// The thread that reads free space for `space`; dropped with the
    /// scanner, first on close.
    space_monitor: Option<crate::engine::space::SpaceMonitor>,
    /// Optional embedded oplog journal (oracle-backed, no-Raft mode).
    ///
    /// `Some` when opened via [`StorageEngine::open_with_oracle`] against a
    /// persistent endpoint. The retained oplog drives crash recovery and
    /// WAL-replay-repair (rebuild a corrupt partition from a checkpoint then
    /// replay forward). In cluster mode this is `None` — the Raft log is the
    /// equivalent retained oplog.
    oplog: Option<Arc<Mutex<EmbeddedOplog>>>,
    /// Syncs what volatile commits left unsynced in `oplog`. `Some` exactly
    /// when `oplog` is.
    journal_flusher: Option<crate::engine::oplog_journal::JournalFlusher>,
    /// This member's own recovery records when `oplog` is `None`: the store's
    /// log is a consensus log, which never carries them. Beside an `oplog`
    /// only one the open found no room to drain, written no longer.
    local_journal: Option<crate::engine::local_journal::LocalJournal>,
    /// Syncs what deferred local records left unsynced. `Some` exactly when
    /// `local_journal` is written.
    local_flusher: Option<crate::engine::oplog_journal::JournalFlusher>,
    /// Memtables written to tables on demand ([`Self::flush_memtables`]):
    /// each costs a table, a manifest and a directory sync.
    memtable_flushes: AtomicU64,
    /// Which journal indices are applied, and the last fold of them into the
    /// partition trees' coverage records. `Some` exactly when `oplog` is.
    coverage: Option<Coverage>,
    /// The timestamp oracle this engine stamps writes with. `Some` only
    /// when opened via [`StorageEngine::open_with_oracle`]. Exposed via
    /// [`StorageEngine::oracle`] so subsystems applying externally
    /// stamped writes (the Raft state machine on followers) can advance
    /// the SAME oracle that local MVCC readers draw snapshots from;
    /// without that, follower reads pin a stale snapshot and observe
    /// none of the replicated data.
    oracle: Option<Arc<coordinode_core::txn::timestamp::TimestampOracle>>,
    /// Each live columnar table's write-pressure series; empty in a build
    /// without columnar support.
    table_metrics: Arc<crate::engine::owned_metrics::TableMetrics>,
    /// The stored nodes of each label that has any, sampled by the capacity
    /// scanner.
    node_counts: Arc<crate::engine::owned_metrics::NodeCounts>,
    /// Partitions whose tree failed to open with positively-identified
    /// structural damage and was repaired (manifest rebuild, block salvage)
    /// during THIS open. Consumed by the repair orchestrator: a lossy
    /// [`replay_scope`](OpenRepair::replay_scope) means the partition owes a
    /// checkpoint + oplog rebuild even though its tree now opens cleanly.
    open_repairs: Vec<OpenRepair>,
    /// Cached write-pressure tier (0/1/2 = None/Slowdown/Stop), latched by
    /// the compaction monitor each poll cycle so the commit-path check is a
    /// single relaxed atomic load.
    write_pressure: Arc<AtomicU8>,
    /// The memtable axis of the same verdict, latched by the flush monitor
    /// as writes fill the memtables and flushes drain them.
    memtable_pressure: Arc<AtomicU8>,
    /// Pauses this node's Raft applies, when a Raft state machine runs over
    /// the engine; read by whatever replaces or copies a partition at an
    /// exact log position. Written once per state machine open.
    raft_fence: parking_lot::RwLock<Option<Arc<dyn raft_coverage::RaftApplyFence>>>,
    /// The group whose log the member running over the engine applies, set
    /// when its node opens: with the deployment, the history its log
    /// positions count entries of.
    log_group: parking_lot::RwLock<Option<coordinode_core::group::GroupId>>,
    /// The lowest Raft log index the latest local checkpoint's trees may
    /// lack, which a partition rebuild from that checkpoint replays from;
    /// the log keeps it. `u64::MAX` when no checkpoint needs any.
    raft_log_keep_from: AtomicU64,
    /// The directory of the checkpoints a repair of this store starts from:
    /// the one under its data directory unless its group's member keeps them
    /// elsewhere.
    /// no-std: spin::Mutex
    checkpoint_root: parking_lot::Mutex<PathBuf>,
    /// Held while one of those checkpoints is made and the older ones go:
    /// its number, the log's floor and what is dropped are of one decision.
    /// no-std: spin::Mutex
    making_base: parking_lot::Mutex<()>,
    /// Where the trees were last bound to the group's log in this process: a
    /// position the applies stand at or past, with the log id of the entry
    /// before it. A table made between two folds takes its bound from here.
    /// Not from the trees beside it: the one furthest behind may be in a
    /// namespace closed since. `None` until a state machine opens.
    /// no-std: spin::Mutex
    #[cfg(feature = "columnar")]
    raft_bound: parking_lot::Mutex<Option<RaftPosition>>,
    /// The names of the tables whose trees the open found gone and whose
    /// catalog, owed a repair itself, could not say which were dropped:
    /// judged once it is whole ([`StorageEngine::lost_tables`]).
    /// no-std: spin::Mutex
    #[cfg(feature = "columnar")]
    suspect_tables: parking_lot::Mutex<Vec<(NamespaceId, String)>>,
    /// Partition captures taken for copies to other nodes, naming each
    /// one's directory.
    partition_captures: AtomicU64,
    /// Serializes writes of the second copy of the consensus records, so a
    /// refresh that read older records never lands after a newer one, and
    /// holds what this process proved about the copy: only what it wrote
    /// durably is known to survive a power cut, not bytes merely read back.
    promise_copy: parking_lot::Mutex<crate::engine::promise::CopyWriter>,
    /// Consumers watching the writes a partition receives (see
    /// [`Self::tap_writes`]).
    write_taps: Arc<crate::engine::tap::WriteTaps>,
    /// Consumers following the Raft entries as they apply (see
    /// [`Self::subscribe_applied`]).
    applied_feed: Arc<crate::engine::applied::AppliedFeed>,
    /// How many applied commits a derived-index worker's subscription holds
    /// ([`StorageConfig::index_feed_capacity`]).
    index_feed_capacity: usize,
    /// [`StorageConfig::text_index_batch`], at least one.
    text_index_batch: usize,
    /// [`StorageConfig::text_index_retry_ms`], at least one.
    text_index_retry: std::time::Duration,
    /// [`StorageConfig::temporal_node_copies`].
    temporal_node_copies: bool,
    /// The transactions open here (see [`Self::await_transactions_through`]).
    open_transactions: Arc<crate::engine::open_txns::OpenTransactions>,
    /// Held by operations that change the trees outside one commit, alone by
    /// a capture or a repair (see [`crate::engine::tree_set`]).
    tree_set: Arc<crate::engine::tree_set::TreeSetGate>,
    /// The catalog's list of tables, set by the layer that owns the catalog;
    /// `None` until it is, and then no capture checks its trees against it.
    catalog: parking_lot::Mutex<Option<Arc<dyn crate::engine::tree_set::CatalogInventory>>>,
    /// Refuses new writes while the disk under a durable endpoint is below
    /// its free-space reserve; shared with the consensus layer, which checks
    /// it before anything reaches its log.
    space: Arc<crate::engine::space::SpaceGuard>,
    /// The owned footprint of every endpoint with a hard limit: every byte
    /// the store's files take there is charged before it is written, and a
    /// client write is admitted against it before it is journaled.
    footprints: crate::engine::footprint::Footprints,
    /// Closes dropped namespaces' trees and removes their directories,
    /// behind the drop.
    reaper: Arc<crate::engine::namespace_reaper::Reaper>,
    /// One reclamation of the footprint at a time: refusals arriving while
    /// one runs wait for its outcome rather than start another.
    footprint_reclaim: parking_lot::Mutex<()>,
    /// Notified by the flush workers each time a table lands: the journal it
    /// covers may go ([`Self::start_journal_reclaim`]).
    table_landed: Arc<coordinode_core::txn::wake::Wake>,
    /// Whether the store's data writes are held in a log their tables
    /// release: its own journal, or a consensus log. Only then does a flush
    /// give room back; without one a flush only takes room a compaction
    /// needs. Shared with the flush manager.
    flushes_release_journal: Arc<std::sync::atomic::AtomicBool>,
    /// Test hook: reclamation fails after its flushes, before any removal.
    #[cfg(test)]
    pub(crate) fail_journal_purge: std::sync::atomic::AtomicBool,
    /// Test hook: run in [`Self::fixed_cut`] once `L` is read and `B` pinned.
    #[cfg(any(test, feature = "test-faults"))]
    pub(crate) on_cut_bound: parking_lot::Mutex<Option<Box<dyn FnMut() + Send>>>,
    /// Test hook: run with a partition once a checkpoint has pinned its tree,
    /// before the next tree is pinned.
    #[cfg(test)]
    pub(crate) on_tree_pinned: parking_lot::Mutex<Option<TreePinnedHook>>,
    /// Test hook: run once, when a partition's rebuild from a checkpoint has
    /// recorded its intent, before it changes the live tree.
    #[cfg(test)]
    pub(crate) on_rows_kept: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// Test hook: run once, when a repair of some ranges has read its source,
    /// before it takes the set of trees.
    #[cfg(test)]
    pub(crate) on_ranges_read: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// Test hook: run once a table's rebuild from a checkpoint has cleared
    /// the live tree, before its history goes back in.
    #[cfg(any(test, feature = "test-faults"))]
    on_rebuild_cleared: parking_lot::Mutex<Option<Box<dyn FnMut() + Send>>>,
    /// Test hook: run once a rebuilt tree or table is on disk, before it is
    /// read back.
    #[cfg(any(test, feature = "test-faults"))]
    on_rebuilt: parking_lot::Mutex<Option<Box<dyn FnMut() + Send>>>,
    /// Test hook: run once a content repair has read and given every row,
    /// before the new tree takes the old one's place.
    #[cfg(any(test, feature = "test-faults"))]
    on_content_given: parking_lot::Mutex<Option<Box<dyn FnMut() + Send>>>,
    /// Test hook: run once a drop within an operation has removed a table's
    /// tree, before the operation goes on to its catalog change.
    #[cfg(any(test, feature = "test-faults"))]
    on_table_dropped: parking_lot::Mutex<Option<Box<dyn FnMut() + Send>>>,
    /// The catalog work done, while a test asks for it.
    #[cfg(any(test, feature = "test-faults"))]
    pub(crate) catalog_trace: crate::engine::catalog_trace::CatalogTrace,
    /// The reads of node records, counted for tests that bound them.
    #[cfg(any(test, feature = "test-faults"))]
    node_reads: crate::engine::node_reads::NodeReadCounts,
    /// Test hook: run once a `STORAGE COLUMNAR` row has landed in its tree.
    #[cfg(any(test, feature = "test-faults"))]
    on_columnar_row: parking_lot::Mutex<Option<Box<dyn FnMut() + Send>>>,
    /// Test hook: run once an install has put a snapshot's rows in a table's
    /// tree, before it writes anything more to it.
    #[cfg(all(feature = "columnar", any(test, feature = "test-faults")))]
    on_table_replaced: parking_lot::Mutex<Option<Box<dyn FnMut() + Send>>>,
    /// Test hook: run once a creation within an operation has its table's
    /// tree and stamp, the registry's lock given back, before it returns.
    #[cfg(any(test, feature = "test-faults"))]
    on_table_created: parking_lot::Mutex<Option<Box<dyn FnMut() + Send>>>,
    /// Test hook: run once a checkpoint has pinned its trees and given the
    /// set of trees back, before it copies anything.
    #[cfg(any(test, feature = "test-faults"))]
    pub(crate) on_trees_pinned: parking_lot::Mutex<Option<Box<dyn FnMut() + Send>>>,
    /// Test hook: run once [`Self::pin_new_snapshot`] has pinned its choice
    /// and released the watermark hold, before it returns.
    #[cfg(any(test, feature = "test-faults"))]
    on_snapshot_pinned: parking_lot::Mutex<Option<Box<dyn FnMut() + Send>>>,
    /// Test hook: run with an entry's index once it is journalled, before
    /// it is applied. Called outside its lock, so a hook holding one entry
    /// back leaves other commits free to journal and apply.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) on_journalled: parking_lot::Mutex<Option<Arc<dyn Fn(u64) + Send + Sync>>>,
    /// Test hook: run with the segment a cut's continuation read found to
    /// hold its next entry, before it opens it.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) on_segment_found:
        parking_lot::Mutex<Option<Box<dyn FnMut(&std::path::Path) + Send>>>,
    /// The lowest journal index a rebuild from the latest local checkpoint
    /// replays from; reclamation keeps it. `u64::MAX` when no checkpoint
    /// needs any.
    journal_keep_from: AtomicU64,
    /// The lowest journal index a registered consumer still needs, published
    /// by its registry; `u64::MAX` when none needs any.
    consumer_journal_floor: AtomicU64,
    /// Set at open while the consumer registry's keyspace holds registrations
    /// whose floors no registry has published yet; collection is held until
    /// one does.
    protections_pending: std::sync::atomic::AtomicBool,
    /// Journal indices held while a consumer registering at them publishes
    /// the floor that keeps them, or for a reader of what they hold.
    journal_holds: crate::engine::oplog_journal::JournalHolds,
    /// Keeps the journal from its first row of a `STORAGE COLUMNAR` table on:
    /// this build writes such rows nowhere, so no fold covers them.
    #[cfg(not(feature = "columnar"))]
    _unapplied_rows: Option<crate::engine::oplog_journal::JournalHold>,
    /// The decoded entries of each log the store's change feeds read, by the
    /// log's directories: one per log, shared by its readers.
    // no-std: spin::Mutex; taken once per read to find the log.
    decoded_logs: parking_lot::Mutex<
        rustc_hash::FxHashMap<Vec<PathBuf>, Arc<crate::engine::decoded_log::DecodedLog>>,
    >,
    /// Where each log a writer opened over this store starts, and its cut
    /// count, as the writer publishes them, by directory.
    // no-std: spin::Mutex; taken when a log opens and a feed first reads it.
    log_floors: parking_lot::Mutex<rustc_hash::FxHashMap<PathBuf, crate::oplog::RetainedFloor>>,
    /// The memory budget of every log's decoded entries.
    decoded_memory: Arc<crate::engine::decoded_log::DecodedMemory>,
    /// Whether the store holds a consensus group's history (its log is bound
    /// to a group, or its trees hold entries of one), as found at open.
    group_history: bool,
    /// This deployment as shared, set once when the open hands it out: what
    /// a [`StorageEngine`] bound to one of its namespaces holds.
    // no-std: once_cell::race::OnceBox
    me: std::sync::OnceLock<std::sync::Weak<Deployment>>,
    /// What opening a namespace's set takes, for one created after the open.
    opener: namespace_open::TreeOpener,
    /// Each namespace's turn at opening or closing its set, so two first
    /// uses of one namespace open its trees once and no use opens them while
    /// they close, without one namespace's turn holding back another's.
    namespace_gates: namespace_gates::NamespaceGates,
    /// Set as the deployment drops, after every tree above in the order the
    /// fields go: a tree persists its deferred flushes as it closes, and what
    /// that writes leaves the next open its room as well.
    closing: Option<crate::engine::footprint::LeavingRoomToOpen>,
    /// The holds on the data directories. Last, so they are released only
    /// once every tree above is closed.
    _directory_locks: crate::format::DirectoryLocks,
}

/// A deployment's store bound to one namespace: what a session, a query, a
/// modality store or a transaction reads and writes through.
///
/// Every partition-addressed read and write here reaches the namespace's own
/// tree of that partition, or the system set's for a partition only the
/// deployment holds ([`Partition::is_deployment`]); a unit it commits names
/// the namespace. Everything the namespaces share is reached through the
/// [`Deployment`] it dereferences to. Cloning it is two reference counts.
///
/// An engine is bound to its namespace when it is made, except a member's
/// engine ([`Deployment::member_engine`]): a member that joins a group holds
/// no namespace until its group's catalog arrives, so its engine binds to
/// the catalog's one namespace on its first use after that. The deployment's
/// own partitions are reached without a binding.
#[derive(Clone)]
pub struct StorageEngine {
    /// Set at construction for an engine of a named namespace, on first use
    /// for a member's. Before the deployment, so the last engine to go lets
    /// its trees close while the deployment still holds their directories.
    /// no-std: once_cell::race::OnceBox
    bound: std::sync::OnceLock<Bound>,
    deployment: Arc<Deployment>,
}

/// The namespace an engine is bound to, with its set of trees.
#[derive(Clone)]
struct Bound {
    namespace: NamespaceId,
    set: Arc<SetTrees>,
}

/// What [`StorageEngine::namespace`] answers for a member's engine bound to
/// no namespace yet. The catalog hands out ids from 1, so no namespace has
/// it, and a unit naming it is refused.
const NO_NAMESPACE: NamespaceId = NamespaceId::from_raw(0);

impl core::ops::Deref for StorageEngine {
    type Target = Deployment;

    #[inline]
    fn deref(&self) -> &Deployment {
        &self.deployment
    }
}

impl core::fmt::Debug for StorageEngine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StorageEngine")
            .field("data_dir", &self.deployment.data_dir)
            .field("namespace", &self.bound.get().map(|bound| bound.namespace))
            .finish_non_exhaustive()
    }
}

/// History entries a replacement import writes between two admissions
/// ([`StorageEngine::import_generation_history`]): admission is an atomic load
/// almost always, so this bounds how far an import runs past a refusal, not
/// what it costs.
pub const IMPORT_ADMISSION_STRIDE: usize = 1024;

/// An inclusive `[min, max]` user-key range, as reported by a lossy open
/// repair ([`OpenRepair::scoped_ranges`]) and consumed by the range-scoped
/// rebuild ([`StorageEngine::repair_partition_ranges_from_checkpoint`]).
pub type KeyRange = (Vec<u8>, Vec<u8>);

/// Owned `(key, value)` rows, as a rebuild exports them from a checkpoint.
type Rows = Vec<(Vec<u8>, Vec<u8>)>;

/// One `STORAGE COLUMNAR` table as a whole-store snapshot carries it: its id
/// and its `(key, value)` rows in key order.
pub type ColumnarTable = (String, Vec<(Vec<u8>, Vec<u8>)>);

/// What an applied metadata command did to the field dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DictionaryChange {
    /// Nothing.
    None,
    /// Bindings above the frontier were added.
    Extended,
    /// Bindings may have landed anywhere, below the frontier included.
    Replaced,
}

/// The engine's cached write-pressure verdict, refreshed by the compaction
/// monitor each poll cycle from the worst per-partition backpressure signal
/// (L0 height, pending-compaction byte debt).
///
/// Nothing in the engine sleeps on this: `Slowdown` raises compaction
/// priority and is exported to metrics, and `Stop` is consulted once per
/// commit ([`crate::engine::transaction::Transaction::commit`]) to reject
/// new client writes with a retryable error until compaction catches up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WritePressure {
    /// Every partition is within its target shape.
    None,
    /// Some partition crossed a slowdown threshold: compaction is being
    /// prioritised; writes still proceed at full rate.
    Slowdown,
    /// Some partition crossed a stop threshold: new client writes should be
    /// rejected (retryable) until the debt drains.
    Stop,
}

impl WritePressure {
    pub(crate) fn from_u8(tier: u8) -> Self {
        match tier {
            0 => Self::None,
            1 => Self::Slowdown,
            _ => Self::Stop,
        }
    }

    /// The worse of two verdicts on one write.
    #[cfg(feature = "columnar")]
    pub(crate) fn worse(self, other: Self) -> Self {
        Self::from_u8((self as u8).max(other as u8))
    }
}

/// A unit's hold on grant changes, kept through its check and apply.
pub(crate) enum AccessHold<'a> {
    /// The unit neither acts for a principal nor changes grants.
    None,
    /// The unit acts for a principal: grant changes wait for it.
    Shared(#[expect(dead_code, reason = "held for its drop")] parking_lot::RwLockReadGuard<'a, ()>),
    /// The unit changes grants: units acting for principals wait for it.
    Exclusive(
        #[expect(dead_code, reason = "held for its drop")] parking_lot::RwLockWriteGuard<'a, ()>,
    ),
}

/// The partition a resolved mutation writes, `None` for one that writes none.
fn mutation_partition(mutation: &Mutation) -> Option<Partition> {
    match mutation {
        Mutation::Put { partition, .. }
        | Mutation::Delete { partition, .. }
        | Mutation::Merge { partition, .. }
        | Mutation::RemoveRange { partition, .. } => Some(Partition::from(*partition)),
        // A table's own tree is none.
        Mutation::TableRow { .. }
        | Mutation::Command(_)
        | Mutation::Derive(_)
        | Mutation::Operation(_)
        | Mutation::Effects(_)
        | Mutation::Namespace(_)
        | Mutation::Actor(_) => None,
    }
}

/// One write to a node-local record ([`StorageEngine::commit_local`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalWrite {
    /// Set `key` in `partition` to `value`.
    Put {
        partition: Partition,
        key: Vec<u8>,
        value: Vec<u8>,
    },
    /// Remove `key` from `partition`.
    Delete { partition: Partition, key: Vec<u8> },
}

impl LocalWrite {
    fn into_mutation(self) -> StorageResult<Mutation> {
        let carried = |partition: Partition| {
            partition.proposal_id().ok_or_else(|| {
                StorageError::InvalidConfig(format!(
                    "the journal carries no node-local record of {}",
                    partition.name()
                ))
            })
        };
        Ok(match self {
            Self::Put {
                partition,
                key,
                value,
            } => Mutation::Put {
                partition: carried(partition)?,
                key,
                value,
            },
            Self::Delete { partition, key } => Mutation::Delete {
                partition: carried(partition)?,
                key,
            },
        })
    }
}

/// Whose a journal entry is: the store's, which subscribers follow, or this
/// node's own recovery records, which they do not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryScope {
    Shared,
    NodeLocal,
}

/// How a crash test ends a store: see [`Deployment::journal_crash_point`].
#[cfg(any(test, feature = "test-faults"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrashKind {
    /// Power lost: every journal entry not synced is gone.
    PowerCut,
    /// The process killed: what it handed to the operating system stays.
    Kill,
}

/// A journal stopped by [`Deployment::hold_journal`]; it answers again
/// once this is dropped.
#[cfg(any(test, feature = "test-faults"))]
#[must_use = "the journal answers again once this is dropped"]
pub struct JournalStall<'a> {
    _held: std::sync::MutexGuard<'a, crate::engine::oplog_journal::EmbeddedOplog>,
}

/// When a [`StorageEngine::commit_local`] call returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalSync {
    /// Once the records are durable: they must survive a crash before the
    /// use they guard begins.
    BeforeUse,
    /// Once they are applied; the next sync covers them, and recovery repairs
    /// their loss.
    Deferred,
}

/// What room under the endpoints' hard limits a node-local record may take.
/// The engine alone lets a record take more than [`Self::BESIDE_PROMISES`],
/// and lends that to the index layer for the one call it is meant for.
#[derive(Debug)]
pub struct RecordRoom(Room);

#[derive(Debug)]
enum Room {
    BesidePromises,
    WithinLimit,
}

impl RecordRoom {
    /// What the writes already admitted leave, as every recovery record.
    pub const BESIDE_PROMISES: Self = Self(Room::BesidePromises);

    /// All there is up to the limit: for the records the install of a Raft
    /// snapshot writes. The applies stand still until it ends, so a write
    /// that is applied after it keeps its promised room until then, and a
    /// record that left it that room would wait for the install writing it.
    /// The trees the install writes are held to the limit alone too.
    pub(crate) const WITHIN_LIMIT: Self = Self(Room::WithinLimit);
}

/// A record of the deployment that the group already decided, for
/// [`StorageEngine::record_applied`]. The set is closed: everything else a
/// caller writes is admitted like any other write.
#[derive(Debug, Clone, Copy)]
pub enum AppliedRecord<'a> {
    /// The membership applied last, encoded as the state machine reads it.
    Membership(&'a [u8]),
    /// The canonical node identity of a member an applied membership removed.
    RetiredIdentity(&'a [u8]),
    /// The history domain of the snapshot being installed, checked against
    /// what this store is bound to.
    HistoryDomain(coordinode_core::group::DeploymentId),
}

/// One partition tree repaired during engine open.
///
/// Produced when the tree's `open` failed structurally (lost manifest
/// pointer, corrupt version log) and the block-salvaging repair rebuilt it
/// from the SSTs on disk. [`replay_scope`](Self::replay_scope) is the replay
/// obligation the repair left behind: `TailOnly` when every block survived,
/// lossy otherwise.
#[derive(Debug)]
pub struct OpenRepair {
    /// The tree that was repaired: a partition's, of the system set or of a
    /// namespace's.
    pub tree: TreeId,
    /// How far back a retained-oplog replay must reach to restore what the
    /// repair could not recover.
    pub replay_scope: lsm_tree::WalReplayScope,
    /// The full repair outcome (recovered / salvaged / unreadable counts,
    /// lost key coverage) for logging and diagnostics.
    pub report: lsm_tree::RepairReport,
}

impl OpenRepair {
    /// `true` when the repair could not recover everything: block salvage
    /// dropped key ranges (or a table's coverage never parsed), so the
    /// partition owes a rebuild from a checkpoint plus oplog replay even
    /// though its tree now reads checksum-clean.
    #[must_use]
    pub fn is_lossy(&self) -> bool {
        !matches!(self.replay_scope, lsm_tree::WalReplayScope::TailOnly)
    }

    /// The inclusive `[min, max]` key ranges the repair lost, when every loss
    /// is key-scopable — the precondition for a range-scoped rebuild
    /// ([`StorageEngine::repair_partition_ranges_from_checkpoint`]) instead
    /// of a full one. `None` when any excluded table's coverage never parsed
    /// (`unknowable_losses`): no key bound can prove a retained row is
    /// unaffected, so only a full rebuild is sound. Also `None` when a loss
    /// reaches the partition's apply-coverage record: without it the open
    /// could not tell which journal entries the rest of the tree holds.
    #[must_use]
    pub fn scoped_ranges(&self) -> Option<Vec<KeyRange>> {
        if !self.report.unknowable_losses.is_empty() {
            return None;
        }
        if self
            .report
            .lost_coverage
            .iter()
            .any(|(_, min, _, _)| coverage::is_reserved(min))
        {
            return None;
        }
        Some(
            self.report
                .lost_coverage
                .iter()
                .map(|(_, min, max, _)| (min.to_vec(), max.to_vec()))
                .collect(),
        )
    }
}

impl StorageEngine {
    /// `deployment` bound to namespace `namespace`, whose set it opens when
    /// it is not open yet.
    ///
    /// # Errors
    ///
    /// The namespace's trees cannot be opened.
    pub fn bind(deployment: Arc<Deployment>, namespace: NamespaceId) -> StorageResult<Self> {
        let set = deployment.namespace_set(namespace)?;
        Ok(Self {
            deployment,
            bound: std::sync::OnceLock::from(Bound { namespace, set }),
        })
    }

    /// The deployment this engine is a namespace of.
    #[inline]
    #[must_use]
    pub fn deployment(&self) -> &Arc<Deployment> {
        &self.deployment
    }

    /// The namespace this engine is bound to, binding a member's engine
    /// first.
    ///
    /// # Errors
    ///
    /// A member's engine whose catalog holds no namespace
    /// ([`StorageError::NoNamespace`]), or the namespace's trees cannot be
    /// opened.
    #[inline]
    fn bound(&self) -> StorageResult<&Bound> {
        match self.bound.get() {
            Some(bound) => Ok(bound),
            None => self.bind_anchor(),
        }
    }

    /// Bind a member's engine to its catalog's anchor namespace
    /// ([`Deployment::anchor_namespace`]).
    #[cold]
    fn bind_anchor(&self) -> StorageResult<&Bound> {
        let namespace = self.deployment.anchor_namespace()?;
        let set = self.deployment.namespace_set(namespace)?;
        Ok(self.bound.get_or_init(|| Bound { namespace, set }))
    }

    /// Whether this engine is bound to a namespace, binding a member's engine
    /// first when its catalog now holds one.
    #[must_use]
    pub fn is_bound(&self) -> bool {
        self.bound().is_ok()
    }

    /// Bind a member's engine once its catalog holds a namespace: `true` once
    /// bound, `false` while the catalog holds none yet.
    ///
    /// # Errors
    ///
    /// The catalog or the namespace's trees cannot be read.
    pub fn try_bind(&self) -> StorageResult<bool> {
        match self.bound() {
            Ok(_) => Ok(true),
            Err(StorageError::NoNamespace { .. }) => Ok(false),
            Err(err) => Err(err),
        }
    }

    /// Record a transaction of this engine's namespace as open until the
    /// returned marker drops. [`Self::await_transactions_through`] waits for
    /// the ones opened before a boundary.
    pub(crate) fn open_transaction(&self) -> crate::engine::open_txns::OpenTransaction {
        let namespace = self.bound().ok().map(|bound| bound.namespace);
        self.deployment
            .open_transactions
            .open(namespace, || self.deployment.coordinator.current_seqno())
    }

    /// Wait until no transaction that may write this engine's namespace and
    /// opened at or before `boundary` (a value of
    /// [`Deployment::snapshot_boundary`]) is still open, polling every
    /// `poll`, for at most `timeout`. Returns how many are still open when
    /// the time ran out. A caller waiting from inside a transaction of its
    /// own leaves the count first ([`Transaction::release_from_schema_waits`](crate::engine::transaction::Transaction::release_from_schema_waits)).
    ///
    /// Only transactions are waited for: a long-lived reader (a backup, a
    /// CDC consumer) writes nothing and is not one; nor is a transaction of
    /// another namespace, which writes nothing here.
    pub fn await_transactions_through(
        &self,
        boundary: lsm_tree::SeqNo,
        poll: std::time::Duration,
        timeout: std::time::Duration,
    ) -> Result<(), usize> {
        let namespace = self.namespace();
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let open = self
                .deployment
                .open_transactions
                .open_through(namespace, boundary);
            if open == 0 {
                return Ok(());
            }
            if std::time::Instant::now() >= deadline {
                return Err(open);
            }
            std::thread::sleep(poll);
        }
    }

    /// The namespace this engine reads and writes. A member's engine bound
    /// to none yet, its catalog holding none, answers an id no namespace
    /// has, under which nothing is written or read.
    #[inline]
    #[must_use]
    pub fn namespace(&self) -> NamespaceId {
        self.bound().map_or(NO_NAMESPACE, |bound| bound.namespace)
    }

    /// The namespace's set of trees.
    ///
    /// # Errors
    ///
    /// As [`Self::bound`].
    #[inline]
    pub(crate) fn set(&self) -> StorageResult<&Arc<SetTrees>> {
        self.bound().map(|bound| &bound.set)
    }

    /// The set a write batch of this engine starts in: the namespace's, or
    /// the system set for a member's engine bound to none, whose batches
    /// write only the deployment's partitions.
    pub(crate) fn batch_set(&self) -> Arc<SetTrees> {
        match self.bound() {
            Ok(bound) => Arc::clone(&bound.set),
            Err(_) => Arc::clone(self.coordinator.sets().system()),
        }
    }

    /// The address of the tree of `part` this engine reaches: the
    /// namespace's, or the system set's for a partition only the deployment
    /// holds.
    #[must_use]
    /// The commits in flight a view of this engine's data waits for: those
    /// of its namespace and the shared ones. An engine bound to no namespace
    /// reads the deployment's state, which every commit can change.
    pub fn view_scope(&self) -> crate::engine::pending::ViewScope {
        match self.bound() {
            Ok(bound) => crate::engine::pending::ViewScope::Namespace(bound.namespace),
            Err(_) => crate::engine::pending::ViewScope::Deployment,
        }
    }

    /// [`Deployment::durable_view`] for a view of this engine's namespace
    /// ([`Self::view_scope`]).
    pub fn namespace_durable_view(&self, view: lsm_tree::SeqNo) -> lsm_tree::SeqNo {
        self.deployment.durable_view_in(self.view_scope(), view)
    }

    /// The complete snapshot a read or transaction of this engine's
    /// namespace takes: below the commits in flight it can see (its own
    /// namespace's and the shared ones), not below a commit confined to
    /// another namespace, which changes nothing it reads. Deployment-wide
    /// work (a capture, a collection bound, a change-feed position) takes
    /// [`Deployment::snapshot`].
    #[cfg_attr(feature = "stage-timing", track_caller)]
    pub fn view_snapshot(&self) -> lsm_tree::SeqNo {
        self.deployment.complete_snapshot_in(self.view_scope())
    }

    /// [`Self::view_snapshot`], already pinned: the view a transaction of
    /// this engine's namespace begins at.
    pub fn pin_latest_view(&self) -> (lsm_tree::SeqNo, Option<SnapshotPin>) {
        self.deployment.pin_new_snapshot(|| self.view_snapshot())
    }

    /// [`Self::pin_latest_view`] for a scan of one shard's nodes: not below a
    /// commit in flight proven to change nothing `scan` reads
    /// ([`PendingCommits::snapshot_floor_for_scan`](crate::engine::pending::PendingCommits::snapshot_floor_for_scan)),
    /// chosen and pinned in one step. An index build reads this way; an
    /// ordinary read takes [`Self::pin_latest_view`].
    pub fn pin_view_for_scan(
        &self,
        scan: crate::engine::pending::NodeScan<'_>,
    ) -> (lsm_tree::SeqNo, Option<SnapshotPin>) {
        self.deployment.pin_new_snapshot(|| {
            self.deployment
                .pending_commits
                .snapshot_floor_for_scan(self.view_scope(), scan, || {
                    self.deployment.coordinator.current_seqno()
                })
        })
    }

    /// [`Self::pin_latest_view`] lowered to [`Self::namespace_durable_view`],
    /// for a read concern that must not see a write a crash can take back.
    pub fn pin_durable_view(&self) -> (lsm_tree::SeqNo, Option<SnapshotPin>) {
        self.deployment
            .pin_new_snapshot(|| self.namespace_durable_view(self.view_snapshot()))
    }

    pub fn tree_id(&self, part: Partition) -> TreeId {
        if part.is_deployment() {
            TreeId::system(part)
        } else {
            TreeId::reached_from(self.namespace(), part)
        }
    }

    /// [`Deployment::commit_local`] of records of this namespace's trees
    /// beside the deployment's own.
    ///
    /// # Errors
    ///
    /// As [`Deployment::commit_local`].
    pub fn commit_local(&self, writes: Vec<LocalWrite>, sync: LocalSync) -> StorageResult<()> {
        self.commit_local_taking(writes, sync, &RecordRoom::BESIDE_PROMISES)
    }

    /// [`Self::commit_local`] of records that may take `room`.
    ///
    /// # Errors
    ///
    /// As [`Self::commit_local`].
    pub fn commit_local_taking(
        &self,
        writes: Vec<LocalWrite>,
        sync: LocalSync,
        room: &RecordRoom,
    ) -> StorageResult<()> {
        let namespace = match self.bound() {
            Ok(bound) => Some(bound.namespace),
            Err(_) => None,
        };
        self.deployment
            .commit_local_in(namespace, writes, sync, room)
    }

    /// Open the store at `config` as a store of one namespace: the host's
    /// choice of its own store, which initializes a fresh one with its one
    /// namespace ([`Deployment::single_store`]).
    ///
    /// # Errors
    ///
    /// As [`Deployment::open`] and [`Deployment::single_store`].
    pub fn open(config: &StorageConfig) -> StorageResult<Self> {
        Deployment::open(config)?.single_store()
    }

    /// [`Deployment::open_with_oracle`], as a store of one namespace.
    ///
    /// # Errors
    ///
    /// As [`Deployment::open_with_oracle`] and [`Deployment::single_store`].
    pub fn open_with_oracle(
        config: &StorageConfig,
        oracle: Arc<coordinode_core::txn::timestamp::TimestampOracle>,
    ) -> StorageResult<Self> {
        Deployment::open_with_oracle(config, oracle)?.single_store()
    }

    /// [`Deployment::open_embedded`], as a store of one namespace.
    ///
    /// # Errors
    ///
    /// As [`Deployment::open_embedded`] and [`Deployment::single_store`].
    pub fn open_embedded(
        config: &StorageConfig,
        oracle: Arc<coordinode_core::txn::timestamp::TimestampOracle>,
    ) -> StorageResult<Self> {
        Deployment::open_embedded(config, oracle)?.single_store()
    }

    /// [`Deployment::open_embedded_with_journal`], as a store of one
    /// namespace.
    ///
    /// # Errors
    ///
    /// As [`Deployment::open_embedded_with_journal`] and
    /// [`Deployment::single_store`].
    pub fn open_embedded_with_journal(
        config: &StorageConfig,
        oracle: Arc<coordinode_core::txn::timestamp::TimestampOracle>,
        journal: OplogJournalConfig,
    ) -> StorageResult<Self> {
        Deployment::open_embedded_with_journal(config, oracle, journal)?.single_store()
    }

    /// [`Deployment::open_restoring`], as a store of one namespace.
    ///
    /// # Errors
    ///
    /// As [`Deployment::open_restoring`] and [`Deployment::single_store`].
    pub fn open_restoring(
        config: &StorageConfig,
        oracle: Arc<coordinode_core::txn::timestamp::TimestampOracle>,
        claim: crate::format::RestoreClaim,
    ) -> StorageResult<Self> {
        Deployment::open_restoring(config, oracle, claim)?.single_store()
    }
}

impl Deployment {
    /// This deployment bound to namespace `namespace`.
    ///
    /// # Errors
    ///
    /// The deployment is being dropped, or the namespace's set cannot be
    /// opened.
    pub fn engine(&self, namespace: NamespaceId) -> StorageResult<StorageEngine> {
        let me = self
            .me
            .get()
            .and_then(std::sync::Weak::upgrade)
            .ok_or_else(|| StorageError::Io("the deployment is closing".into()))?;
        StorageEngine::bind(me, namespace)
    }

    /// Hand the opened deployment out shared.
    fn shared(self) -> Arc<Self> {
        let shared = Arc::new(self);
        // Set once, here, before anyone else holds it.
        shared.me.get_or_init(|| Arc::downgrade(&shared));
        shared
    }

    /// Open or create a deployment's store at the configured path.
    pub fn open(config: &StorageConfig) -> StorageResult<Arc<Self>> {
        let gc_watermark = Arc::new(AtomicU64::new(0));
        let seqno: lsm_tree::SharedSequenceNumberGenerator =
            Arc::new(lsm_tree::SequenceNumberCounter::default());
        Self::finish_open(config, seqno, gc_watermark, None, None)
    }

    /// Open with a custom `TimestampOracle` as the seqno generator.
    ///
    /// Every write's LSM seqno equals the oracle's timestamp, enabling
    /// native MVCC via `snapshot_at(ts)`. The oracle must be shared with
    /// the transaction layer via `Arc`.
    pub fn open_with_oracle(
        config: &StorageConfig,
        oracle: std::sync::Arc<coordinode_core::txn::timestamp::TimestampOracle>,
    ) -> StorageResult<Arc<Self>> {
        let gc_watermark = Arc::new(AtomicU64::new(0));
        let seqno: lsm_tree::SharedSequenceNumberGenerator =
            Arc::new(OracleSeqnoGenerator(Arc::clone(&oracle)));
        Self::finish_open(config, seqno, gc_watermark, Some(oracle), None)
    }

    /// Open an embedded (no-Raft) engine backed by the oracle plus a RETAINED
    /// oplog journal.
    ///
    /// Like [`open_with_oracle`](Self::open_with_oracle), every write's LSM
    /// seqno equals the oracle timestamp — but in addition every proposal is
    /// journalled to a retained oplog (at the oplog-eligible endpoint), so the
    /// engine survives a crash by replaying the un-flushed tail and can repair
    /// a corrupt partition from a checkpoint plus oplog replay
    /// ([`StorageEngine::repair_partition_from_checkpoint`]).
    ///
    /// In-memory configs (every endpoint `Volatile`) get no journal — there is
    /// no durable place to keep it; durability there is best-effort by design.
    pub fn open_embedded(
        config: &StorageConfig,
        oracle: std::sync::Arc<coordinode_core::txn::timestamp::TimestampOracle>,
    ) -> StorageResult<Arc<Self>> {
        let gc_watermark = Arc::new(AtomicU64::new(0));
        let seqno: lsm_tree::SharedSequenceNumberGenerator =
            Arc::new(OracleSeqnoGenerator(Arc::clone(&oracle)));
        Self::finish_open(
            config,
            seqno,
            gc_watermark,
            Some(oracle),
            Some(OplogJournalConfig::from(config)),
        )
    }

    /// [`open_embedded`](Self::open_embedded) with an explicit oplog journal
    /// configuration (retention window, segment rotation thresholds).
    pub fn open_embedded_with_journal(
        config: &StorageConfig,
        oracle: std::sync::Arc<coordinode_core::txn::timestamp::TimestampOracle>,
        journal: OplogJournalConfig,
    ) -> StorageResult<Arc<Self>> {
        let gc_watermark = Arc::new(AtomicU64::new(0));
        let seqno: lsm_tree::SharedSequenceNumberGenerator =
            Arc::new(OracleSeqnoGenerator(Arc::clone(&oracle)));
        Self::finish_open(config, seqno, gc_watermark, Some(oracle), Some(journal))
    }

    /// Bring a store the non-replicated build wrote to the cut a replicated
    /// group starts from.
    ///
    /// Its journal's entries are replayed and flushed into the partition
    /// trees, which then hold every one of them, and the journal's segments
    /// are removed: the consensus log that follows lives where the journal
    /// did, and an entry of the old journal read as one of the new log is
    /// refused. Interrupted at any point, it is run again on the next open:
    /// entries the trees already hold are not replayed twice. Returns whether
    /// there was a journal to retire; a store without one, or whose log is
    /// already a consensus log, is left as it is.
    ///
    /// Must run with no engine open on the store.
    ///
    /// # Errors
    ///
    /// The journal cannot be read or replayed, the flush fails, or a segment
    /// cannot be removed.
    pub fn retire_embedded_journal(config: &StorageConfig) -> StorageResult<bool> {
        use crate::oplog::OplogOp;
        use crate::oplog::manager::OplogManager;

        let Ok(endpoint) = config.select_oplog_endpoint(0) else {
            return Ok(false);
        };
        let dir = endpoint.path.join("oplog").join("0");
        if !dir.exists() {
            return Ok(false);
        }
        let journal = OplogJournalConfig::from(config);
        let open_log = || {
            OplogManager::open(
                &dir,
                0,
                journal.max_segment_bytes,
                journal.max_segment_entries,
                journal.retention_secs,
            )
        };
        // A consensus log frames every entry; a journal entry carries the
        // unit itself. The newest entry tells which this directory holds.
        let consensus = |op: &OplogOp| {
            matches!(
                op,
                OplogOp::RaftEntry { .. } | OplogOp::RaftTruncation { .. }
            )
        };
        // Read only: an open would recover a damaged segment of a consensus
        // log without knowing what that log must keep, and cut away entries
        // already acknowledged before the log's own open could refuse it.
        match OplogManager::peek_last_entry(&dir, 0)? {
            None => return Ok(false),
            Some(last) if last.ops.iter().any(consensus) => return Ok(false),
            Some(_) => {}
        }
        {
            let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
            let engine = Self::open_embedded(config, oracle)?;
            // Every entry is in a tree's memtable after the replay. The base
            // goes into every tree, as before a purge, so a removal cut short
            // below leaves a journal whose missing prefix every tree covers.
            let covered = engine.persist_coverage_base()?;
            let next = match &engine.oplog {
                Some(log) => log
                    .lock()
                    .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?
                    .next_index(),
                None => 0,
            };
            if covered < next {
                return Err(StorageError::Io(format!(
                    "the journal holds entries up to {next} but the trees cover only below \
                     {covered}; not retiring it"
                )));
            }
        }
        open_log()?.truncate_all()?;
        // The consensus log starts in this directory next: the removals are
        // made durable first, so a power cut cannot bring old journal
        // segments back beside it.
        sync_dir(&dir)?;
        tracing::info!(dir = %dir.display(), "embedded journal retired into the store");
        Ok(true)
    }

    /// Open the directories `claim` holds for the restore that claimed them,
    /// as [`Self::open_with_oracle`] does: the claim's holds pass to the
    /// engine, and the unfinished restore it is for does not refuse the
    /// open. The restore installs its image through this engine and ends
    /// with [`crate::format::finish_restore`] before dropping it.
    ///
    /// # Errors
    ///
    /// As [`Self::open_with_oracle`];
    /// [`StorageError::RestoreTarget`] when `config` names other
    /// directories than the claim covers.
    pub fn open_restoring(
        config: &StorageConfig,
        oracle: std::sync::Arc<coordinode_core::txn::timestamp::TimestampOracle>,
        claim: crate::format::RestoreClaim,
    ) -> StorageResult<Arc<Self>> {
        let gc_watermark = Arc::new(AtomicU64::new(0));
        let seqno: lsm_tree::SharedSequenceNumberGenerator =
            Arc::new(OracleSeqnoGenerator(Arc::clone(&oracle)));
        // No batch of a restore needs to be durable on its own: its claim
        // keeps a cut-short install unserved and the rerun starts it over,
        // and the restore persists once before it ends the claim. Full
        // memtables still flush in the background.
        let mut config = config.clone();
        config.flush_policy = FlushPolicy::Manual;
        Self::finish_open_with(
            &config,
            seqno,
            gc_watermark,
            Some(oracle),
            None,
            Some(claim),
        )
    }

    fn finish_open(
        config: &StorageConfig,
        seqno: lsm_tree::SharedSequenceNumberGenerator,
        gc_watermark: Arc<AtomicU64>,
        oracle: Option<std::sync::Arc<coordinode_core::txn::timestamp::TimestampOracle>>,
        journal_config: Option<OplogJournalConfig>,
    ) -> StorageResult<Arc<Self>> {
        Self::finish_open_with(config, seqno, gc_watermark, oracle, journal_config, None)
    }

    /// The closed bound the deployment's records hold, `0` for none: the
    /// ledger's stored end goes to `closure_held`, and nothing the open or its
    /// maintenance collects goes past the bound.
    fn restore_closed_bound(
        records: &lsm_tree::AnyTree,
        seqno: lsm_tree::SeqNo,
        closure_held: &AtomicU64,
        gc_controller: &crate::engine::coordinator::GcWatermarkController,
    ) -> StorageResult<u64> {
        use crate::engine::closure_ledger::{ClosureLedger, HEAD_KEY};
        let head = records
            .get(HEAD_KEY, seqno)
            .map_err(|e| StorageError::Io(format!("schema get closed bound: {e}")))?;
        let Some(head) = head else {
            return Ok(0);
        };
        closure_held.store(
            ClosureLedger::stored_held(&head)?,
            std::sync::atomic::Ordering::Release,
        );
        // A capture of the store reads at its closed bound.
        let below = ClosureLedger::stored_below(&head)?;
        if below > 0 {
            gc_controller.hold_closed_bound(below);
        }
        Ok(below)
    }

    fn finish_open_with(
        config: &StorageConfig,
        seqno: lsm_tree::SharedSequenceNumberGenerator,
        gc_watermark: Arc<AtomicU64>,
        oracle: Option<std::sync::Arc<coordinode_core::txn::timestamp::TimestampOracle>>,
        journal_config: Option<OplogJournalConfig>,
        claim: Option<crate::format::RestoreClaim>,
    ) -> StorageResult<Arc<Self>> {
        // Before anything reads the directory: the directories are taken,
        // and one of another engine format is migrated or refused here,
        // never opened as it is.
        let crate::format::Prepared {
            format,
            locks: directory_locks,
            left_by_published,
        } = match claim {
            Some(claim) => crate::format::prepare_restoring(config, claim)?,
            None => crate::format::prepare(config)?,
        };

        // Built here rather than inside the coordinator: the capacity scanner
        // is spawned below, before the coordinator exists, and its cascade
        // eviction compacts — so it needs to publish and read the same
        // watermark.
        // Shared with the watermark controller: a snapshot stops below the
        // oldest commit in flight, and the watermark must not pass it.
        let pending_commits = Arc::new(crate::engine::pending::PendingCommits::new(
            config.max_commits_in_flight,
        ));
        let gc_controller = LocalMultiModalCoordinator::build_gc_controller(
            Arc::clone(&gc_watermark),
            seqno.clone(),
            Arc::clone(&pending_commits),
            oracle.is_some(),
            retention_window_to_us(std::time::Duration::from_secs(config.retention_window_secs)),
        );
        // Until the trees tell whether a group's log applies to them, as if
        // one did that has closed nothing: collected now, history below its
        // first bound would be gone before a view stands there.
        if oracle.is_some() {
            gc_controller.hold_closed_bound(0);
        }

        // The footprints start with what the endpoints already hold. Opening
        // raises no limit: a store that fits its limit opens within it, and
        // one that holds more has the bounded room of a pending limit.
        let footprints = crate::engine::footprint::Footprints::open(&config.endpoints)
            .map_err(|e| StorageError::Io(format!("measure the endpoints' footprint: {e}")))?;
        let config = config
            .clone()
            .with_fs(tree_filesystem(config.fs.as_ref(), &footprints));
        let config = &config;

        // Shared block cache across all partition trees.
        let cache = Arc::new(lsm_tree::Cache::with_capacity_bytes(
            config.block_cache_bytes,
        ));

        // Two-pass open (per-LSM-level endpoint routing):
        //
        // **Pass 1**: open the deployment's records tree with no per-level
        // routing. It holds the routing of every other tree, so it has to be
        // reachable before we can decide where other trees' SSTs should
        // land. It stays single-tier on the primary endpoint by design: its
        // records are small and the bootstrap problem
        // (routing-needed-to-open-the-routing-store) does not arise.
        //
        // **Pass 2**: for each other tree, load the persisted
        // [`PartitionRouting`] from the deployment's records or initialise
        // (compute + persist) it on first open against this endpoint set, and
        // open the tree with `level_routes` derived from it. A namespace's
        // Schema tree stays single-tier like the deployment's: metadata.
        let mut trees = HashMap::with_capacity(Partition::all().len());
        let mut open_repairs: Vec<OpenRepair> = Vec::new();

        // Structural open failures (lost `current` pointer, corrupt version
        // log) are repaired in place with block salvage rather than failing
        // the whole engine open: recovery must always yield an openable
        // engine, with any loss REPORTED (via `open_repairs`) for the repair
        // orchestrator to replay, never a dead end. Config-level mistakes
        // (wrong comparator, missing dictionary) still propagate as errors.
        let repair_policy = lsm_tree::RepairPolicy::default().salvage(true);

        // One write buffer for every partition tree: the memtable axis of the
        // write-pressure verdict bounds their unflushed bytes together.
        let write_buffer = Arc::new(lsm_tree::WriteBufferBudget::default());
        // See `StorageEngine::closure_held`.
        let closure_held = AtomicU64::new(NO_CLOSURE_LEDGER);
        // One maintenance budget for every tree's compaction and the scrub:
        // the trees share the disks the foreground needs.
        let maintenance = new_maintenance_budget(
            config.maintenance_bytes_per_sec,
            config.maintenance_backoff_ms,
        );
        // One account of the room compactions in progress hold, for every
        // tree: they share the endpoints' volumes, so each reserves against
        // what the others still have to write rather than the same free bytes.
        let capacity = Arc::new(lsm_tree::CapacityPool::default());
        // One record of the devices' I/O schedulers and one scan read-ahead
        // limit for every tree, also those opened later.
        let tuning = Arc::new(namespace_open::TreeTuning::new(
            config.scan_read_ahead_bytes,
        ));
        // Each live columnar table's write-pressure series, of every
        // namespace.
        let table_metrics = Arc::new(crate::engine::owned_metrics::TableMetrics::default());
        let mut opener = namespace_open::TreeOpener {
            config: config.clone(),
            seqno: Arc::clone(&seqno),
            cache: Arc::clone(&cache),
            write_buffer: Arc::clone(&write_buffer),
            maintenance: Arc::clone(&maintenance),
            capacity,
            tuning,
            repair_policy,
            // Filled in by pass 2.
            routing: HashMap::new(),
            #[cfg(feature = "columnar")]
            table_metrics: Arc::clone(&table_metrics),
        };

        // Pass 1: the deployment's records (single-tier, no routing).
        let (deployment_tree, deployment_repair) =
            opener.open_system(Partition::Deployment, None)?;
        trees.insert(Partition::Deployment, deployment_tree.clone());

        // Restore seqno from the deployment's records BEFORE reading routing:
        // the routing get() needs a fresh seqno bound so it observes prior
        // persisted writes, and one above the tree's retention floor so it is
        // served at all. The two differ most here: these rows are as old as
        // the database while the floor is as recent as the last compaction,
        // so a clock that restarts behind that compaction would otherwise
        // read below the floor and fail the open. Same seeding as the
        // whole-engine restore below, for the one tree read before it.
        raise_seqno_past(&seqno, std::iter::once(&deployment_tree));
        // Nothing reads the deployment's records as an answer until they are
        // proved; a rebuild the tree is owed runs once the journal is read.
        let settled = deployment_bootstrap::Bootstrap {
            config,
            records: &deployment_tree,
            repair: deployment_repair.as_ref(),
            seqno: &seqno,
            journaled: journal_config.is_some() && config.select_oplog_endpoint(0).is_ok(),
            maintenance: &maintenance,
        }
        .settle()?;
        let deployment_verified = settled.verified;
        let records_whole = settled.whole;
        let closed_below = Self::restore_closed_bound(
            &deployment_tree,
            seqno.get(),
            &closure_held,
            &gc_controller,
        )?;

        // Intents live as files of the data directory itself: a store whose
        // directory is not one on disk (a memory filesystem) keeps none.
        let durable_intents = config.data_dir().is_dir();
        // Pass 2: the deployment's other trees, and every partition's routing.
        let flush_landing = opener.open_routed(&deployment_tree, &mut trees, &mut open_repairs)?;
        let fs: Arc<dyn lsm_tree::fs::Fs> = config.fs.clone().unwrap_or_else(default_filesystem);
        let reaper = Arc::new(crate::engine::namespace_reaper::Reaper::start(
            config.endpoints.clone(),
            Arc::clone(&fs),
        )?);
        let mut namespace_sets =
            opener.open_known_namespaces(&deployment_tree, &reaper, &mut open_repairs)?;

        // Registrations a consumer registry recorded in an earlier run hold
        // history this engine cannot read the bounds of: their registry
        // publishes them once it recovers. Until then nothing is collected,
        // neither MVCC history nor journal, so no reclamation this open
        // starts runs ahead of the protections the store owes.
        let protections_pending = trees
            .get(&Partition::Registry)
            .is_some_and(holds_user_records);
        if protections_pending {
            gc_controller.set_external_floor(0);
        }

        // The member-local journal is read first and changes nothing: a store
        // whose trees do not account for all of it is refused before either
        // journal is repaired.
        let found_local = find_local_journal(config, journal_config.is_some())?;
        if journal_config.is_some()
            && let Some(found) = &found_local
        {
            // A store with a journal of its own is no group's member: nothing
            // else keeps what its trees lack.
            over_every_set(&trees, &namespace_sets, |targets| {
                crate::engine::local_journal::Proven::by(targets, found, || Ok(false)).map(drop)
            })?;
        }

        // Whoever reads a table from a cut asks for its tree and finds none;
        // the rest of the cut is whole.
        #[cfg(feature = "columnar")]
        if journal_config.is_none() && !config.read_base {
            journal_replay::refuse_undeclared_trees(
                config.data_dir(),
                &namespace_sets,
                &open_repairs,
            )?;
        }

        // ── Embedded oplog journal: open + crash recovery ────────────────────
        // Before the seqno restore below, so the restored watermark covers the
        // replayed entries.
        let replayed = match journal_config {
            Some(journal_config) => journal_replay::JournalReplay::new(
                config,
                &footprints,
                &trees,
                &opener,
                &mut namespace_sets,
                &mut open_repairs,
            )?
            .run(
                journal_config,
                &pending_commits,
                settled,
                deployment_repair.as_ref(),
            )?,
            None => journal_replay::Replayed::default(),
        };
        let journal_replay::Replayed {
            journal: oplog,
            deployment_rebuilt,
            #[cfg(feature = "columnar")]
                columnar: mut columnar_replay,
            #[cfg(not(feature = "columnar"))]
            unapplied_from,
        } = replayed;
        let journal_holds = crate::engine::oplog_journal::JournalHolds::default();
        #[cfg(not(feature = "columnar"))]
        let unapplied_rows = unapplied_from.map(|index| {
            tracing::warn!(
                index,
                "the journal holds rows of STORAGE COLUMNAR tables, which this build cannot \
                 apply; it is kept from there on until a build with columnar support opens the \
                 store"
            );
            crate::engine::oplog_journal::JournalHold::take(&journal_holds, index)
        });
        // A rebuilt deployment tree's repair is met; any other stays owed.
        if let Some(repair) = deployment_repair
            && !deployment_rebuilt
        {
            open_repairs.push(repair);
        }

        // ── Member-local journal: open + crash recovery ─────────────────────
        // Over the sets open now: the replay may have opened a namespace.
        let journaled = oplog.is_some();
        let local_journal = found_local
            .map(|found| {
                over_every_set(&trees, &namespace_sets, |targets| {
                    crate::engine::local_journal::LocalJournal::open(
                        found,
                        &OplogJournalConfig::from(config),
                        targets,
                        footprints.clone(),
                        || Ok(!journaled && bound_to_a_group(config)?),
                    )
                })
            })
            .transpose()?;
        // Restore the seqno counter so reads see all data written in a
        // previous session.
        raise_seqno_past(
            &seqno,
            trees.values().chain(
                namespace_sets
                    .values()
                    .flat_map(|set| set.iter().map(|(_, tree)| tree)),
            ),
        );

        settle_namespaces(
            &deployment_tree,
            &seqno,
            &mut namespace_sets,
            &table_metrics,
            &reaper,
        )?;
        // Before anything reads a tree or flushes one: what the lost records
        // said of the index copies is replaced by a check of each. The
        // consensus records are the member's log to restore from their second
        // copy, or to refuse.
        if let Some(local) = local_journal
            .as_ref()
            .filter(|local| local.beginning_lost())
        {
            tracing::warn!(
                "the member's own tree and the beginning of its journal are lost; every index \
                 copy is checked before it is used"
            );
            over_every_set(&trees, &namespace_sets, |targets| {
                local.exclude_index_copies(targets, || seqno.next())
            })?;
        }

        // No coverage base is written at open, and nothing is flushed for one:
        // a tree with no record is replayed exactly from a journal that holds
        // every entry from the first (above), and its first flush carries the
        // markers of what it took.
        let (oplog, journal_flusher, coverage) = match oplog {
            Some(journal) => {
                let coverage = Coverage::new(journal.next_index());
                coverage.set_purged_below(settle_closed_sets(
                    &deployment_tree,
                    &seqno,
                    &namespace_sets,
                    records_whole || deployment_rebuilt,
                )?);
                let journal = Arc::new(Mutex::new(journal));
                let flusher = crate::engine::oplog_journal::JournalFlusher::start(
                    &journal,
                    Some(std::time::Duration::from_millis(
                        config.volatile_flush_interval_ms,
                    )),
                )?;
                (Some(journal), Some(flusher), Some(coverage))
            }
            None => (None, None, None),
        };
        // A member's own deferred records (the commit point with every synced
        // group of the consensus log, index marks) were promised durable to
        // nobody: recovery repairs their loss, and every record that guards a
        // use is synced by its writer. So they are synced for their size
        // only, never for their age: a timed sync of this journal would run
        // beside every sync of the consensus log on the same device.
        let local_flusher = match &local_journal {
            Some(local) => Some(crate::engine::oplog_journal::JournalFlusher::start(
                local.log(),
                None,
            )?),
            None => None,
        };
        // The journal a flush syncs before it writes a table: a table never
        // holds an effect of an entry that journal could still lose. A store
        // keeps one of the two; one with its own journal drains the local
        // one at open, before any flush.
        let flush_journal = oplog
            .clone()
            .or_else(|| local_journal.as_ref().map(|local| Arc::clone(local.log())));

        let tiered_cache = open_tiered_cache(&config.cache, &footprints);

        // Start background flush manager. Its monitor sleeps until the write
        // path's trigger, a finished flush or a memtable's age wakes it; the
        // compaction monitor sleeps until a flush or a compaction wakes it.
        let flush_wake = Arc::new(coordinode_core::txn::wake::Wake::default());
        let compaction_wake = Arc::new(coordinode_core::txn::wake::Wake::default());
        let flush_thresholds = Arc::new(crate::engine::flush::FlushThresholds::new(
            config.max_write_buffer_bytes,
            |part| {
                flush_landing
                    .get(&part)
                    .and_then(|path| footprints.for_path(path))
                    .cloned()
            },
        ));
        let flush_trigger = Arc::new(crate::engine::flush::FlushTrigger::new(
            Arc::clone(&flush_wake),
            Arc::clone(&flush_thresholds),
        ));
        // The memtable axis of the write-pressure verdict, latched by the
        // flush monitor, which writes and finished flushes wake.
        let memtable_pressure = Arc::new(AtomicU8::new(0));

        // From here on the trees are found by set: the background services
        // list them afresh on every pass.
        let sets = open_sets_of(&trees, namespace_sets);
        // Every namespace's columnar tables, listed afresh on each pass of
        // the flush and compaction monitors.
        #[cfg(feature = "columnar")]
        let table_source = || -> Option<crate::engine::flush::TableSource> {
            let sets = Arc::clone(&sets);
            Some(Box::new(move || sets.table_trees()))
        };
        #[cfg(not(feature = "columnar"))]
        let table_source = || -> Option<crate::engine::flush::TableSource> { None };
        let flushed_tables = table_source();
        let table_landed = Arc::new(coordinode_core::txn::wake::Wake::default());
        // A consensus binding, read once the engine is built, sets it too.
        let flushes_release_journal = Arc::new(std::sync::atomic::AtomicBool::new(oplog.is_some()));
        let repairs = Arc::default();
        let flush_manager = FlushManager::start(
            Arc::clone(&sets),
            gc_controller.watermarks(),
            Arc::clone(&flush_thresholds),
            config.flush_workers,
            config.max_memtable_age_secs,
            flush_wake,
            Arc::clone(&compaction_wake),
            flush_journal,
            crate::engine::flush::MemtablePressure {
                budget: write_buffer,
                thresholds: config.backpressure.memtable_thresholds(),
                tier: Arc::clone(&memtable_pressure),
            },
            flushed_tables,
            footprints.clone(),
            Arc::clone(&table_landed),
            Arc::clone(&flushes_release_journal),
            Arc::clone(&repairs),
        )?;

        set_backpressure_thresholds(config, &trees)?;

        // Start background compaction scheduler. It latches the worst
        // per-partition backpressure verdict into `write_pressure` each poll
        // cycle; the commit path reads it as a single atomic load.
        let write_pressure = Arc::new(AtomicU8::new(0));
        // The monitor's count of the copies a namespace stored before this
        // open, for the namespaces whose fills asked for it: read straight
        // from their open trees, holding nothing that owns the monitor.
        let copy_upkeep: crate::engine::compaction::CopyUpkeep = {
            let sets = Arc::clone(&sets);
            let seqno = seqno.clone();
            Box::new(move || crate::engine::node_copies::count_requested(&sets, seqno.get()))
        };
        let compaction_scheduler = CompactionScheduler::start(
            Arc::clone(&sets),
            gc_controller.watermarks(),
            config.compaction_workers,
            config.compaction_l0_urgent_threshold,
            config.backpressure.bytes_slowdown,
            Arc::clone(&write_pressure),
            Arc::clone(&compaction_wake),
            config.compaction_strategy,
            table_source(),
            copy_upkeep,
        )?;
        // The rate client writes are held to while a partition is past its
        // slowdown threshold.
        let write_slowdown = Arc::new(lsm_tree::rate_limiter::RateLimiter::new(
            config.write_slowdown_bytes_per_sec,
        ));

        info!(
            path = %config.data_dir().display(),
            endpoints = config.endpoints.len(),
            partitions = trees.len(),
            cache_layers = config.cache.layers.len(),
            flush_workers = config.flush_workers,
            compaction_workers = config.compaction_workers,
            "storage engine opened"
        );

        let capacity_arc = Arc::new(capacity_at_open(&config.endpoints, &footprints));

        // Spawn the background scanner. It samples every partition's
        // footprint on every deployment; the capacity report and cascade
        // eviction run only where an endpoint has a `hard_limit_bytes`. The
        // closure captures cheap snapshots (AnyTree is internally Arc'd) so
        // no circular reference with `Self`.
        let node_counts = Arc::new(crate::engine::owned_metrics::NodeCounts::default());
        let capacity_scanner = {
            let node_counts_c = Arc::clone(&node_counts);
            let tracked = config.endpoints.iter().any(|ep| ep.hard_limit_bytes > 0);
            let tracker_c = Arc::clone(&capacity_arc);
            let endpoints_c = config.endpoints.clone();
            let sets_c = Arc::clone(&sets);
            let seqno_c = Arc::clone(&seqno);
            let footprints_c = footprints.clone();
            let gc_controller_c = Arc::clone(&gc_controller);
            let interval = std::time::Duration::from_secs(5);
            Some(
                crate::engine::capacity::CapacityScanner::start(interval, move || {
                    publish_label_counts(&sets_c, &seqno_c, &node_counts_c);
                    let trees_c = sets_c.list();
                    #[cfg(feature = "lsm-metrics")]
                    publish_tree_metrics(&trees_c);
                    if !tracked {
                        publish_footprint(&trees_c);
                        return;
                    }
                    run_capacity_refresh(&tracker_c, &endpoints_c, &trees_c, &footprints_c, |id| {
                        run_cascade_evict(
                            &endpoints_c,
                            &sets_c,
                            &seqno_c,
                            &|part| gc_controller_c.maintenance_compaction_threshold_for(part),
                            id,
                        )
                    });
                })
                .map_err(|e| StorageError::InvalidConfig(format!("spawn capacity scanner: {e}")))?,
            )
        };
        // Free space is read here, never on a write: see `SpaceGuard`.
        let space = Arc::new(
            crate::engine::space::SpaceGuard::new(config).with_footprints(footprints.clone()),
        );
        let space_monitor = Some(space.start_monitor()?);

        // Restore the shared seqno past any persisted columnar write (the
        // partition-only restore above misses a columnar-only seqno line), then
        // replay the journalled columnar rows that did not reach an SST — the
        // mirror of the partition replay loop, routed to the table registry.
        #[cfg(feature = "columnar")]
        let suspect_tables = std::mem::take(&mut columnar_replay.suspects);
        #[cfg(feature = "columnar")]
        journal_replay::replay_columnar_rows(
            &sets,
            &footprints,
            &seqno,
            coverage.as_ref(),
            columnar_replay,
        )?;

        // A capture a crash left behind belongs to no copy.
        remove_dir_with(
            &*fs,
            &config.data_dir().join(raft_coverage::PARTITION_CAPTURE_DIR),
        )?;

        // Durable evidence, not a running state machine: a member's store
        // opened offline holds its group's history all the same.
        let group_history = match config.select_oplog_endpoint(0) {
            Ok(endpoint) => group_history_evidence(&endpoint.path, &trees)?.is_some(),
            Err(_) => false,
        };
        // No group's log: the store's own clock bounds what it collects.
        if closed_below == 0 && !group_history {
            gc_controller.hold_closed_bound(u64::MAX);
        }
        // A rebuild of the deployment's records still owed after the open (a
        // transfer from a peer cut short) leaves the tree without the ledger
        // it is to install.
        let intents = if durable_intents {
            read_rebuild_intents(config.data_dir())?
        } else {
            RebuildIntents::default()
        };
        let schema_owed = intents
            .trees
            .contains(&TreeId::system(Partition::Deployment));
        // A rebuild owed may need every entry the journal still holds: none
        // is removed until whoever runs it says how much is needed after it
        // ([`Self::set_journal_keep_from`]).
        let journal_owed = oplog.is_some() && owes_rebuild(&intents, &open_repairs, &sets);
        let coordinator = LocalMultiModalCoordinator::new(
            sets,
            Arc::clone(&seqno),
            cache,
            gc_watermark,
            gc_controller,
            flush_trigger,
        );
        // Brought up to the clock the open moved, the window held all along.
        coordinator.advance_gc_watermark();
        // The open succeeded: the directory now records its format and
        // layout, and a restore published into it is over. An open refused
        // above leaves the old marker and claims, so the store it refused
        // stays as its writer left it.
        crate::format::settle(&format, &footprints)?;
        crate::format::clear_published(&left_by_published)?;
        let mut engine = Self {
            flush_manager: Some(flush_manager),
            compaction_scheduler: Some(compaction_scheduler),
            coordinator,
            claim_registry: Arc::new(crate::engine::claims::ClaimRegistry::new(
                config.max_invariant_claims,
            )),
            schema_generation: AtomicU64::new(0),
            repairs,
            found_damaged: parking_lot::Mutex::new(rustc_hash::FxHashSet::default()),
            metadata_decisions: parking_lot::Mutex::new(()),
            operation_decisions: crate::engine::operations::DecisionLocks::default(),
            access_decisions: parking_lot::RwLock::new(()),
            field_dictionary_generation: AtomicU64::new(0),
            field_dictionary_epoch: AtomicU64::new(0),
            pending_commits,
            closure_frontier: AtomicU64::new(0),
            raft_effects_ceiling: AtomicU64::new(0),
            closure: parking_lot::Mutex::new(ClosureState::default()),
            flush_thresholds,
            closure_held,
            snapshot_wait: std::sync::atomic::AtomicU64::new(config.snapshot_wait_ms),
            node_shard: std::sync::atomic::AtomicU16::new(config.node_shard),
            flush_policy: config.flush_policy,
            oplog_config: OplogJournalConfig::from(config),
            tiered_cache,
            access_tracker: AccessTracker::new(),
            data_dir: config.data_dir().to_path_buf(),
            fs,
            tree_sync: config.oplog_sync_method.tree_sync_mode(),
            deployment_verified,
            ledger_owed: std::sync::atomic::AtomicBool::new(schema_owed),
            trees_owed_at: std::sync::atomic::AtomicU64::new(u64::MAX),
            install_hold: Default::default(),
            maintenance,
            write_slowdown,
            compaction_wake,
            endpoints: config.endpoints.clone(),
            capacity: capacity_arc,
            capacity_scanner,
            space_monitor,
            oplog,
            journal_flusher,
            local_journal,
            local_flusher,
            memtable_flushes: AtomicU64::new(0),
            coverage,
            oracle,
            table_metrics,
            node_counts,
            open_repairs,
            write_pressure,
            memtable_pressure,
            raft_fence: parking_lot::RwLock::new(None),
            log_group: parking_lot::RwLock::new(None),
            raft_log_keep_from: AtomicU64::new(u64::MAX),
            making_base: parking_lot::Mutex::new(()),
            checkpoint_root: parking_lot::Mutex::new(crate::engine::rebuild::checkpoint_root(
                config.data_dir(),
            )),
            #[cfg(feature = "columnar")]
            raft_bound: parking_lot::Mutex::new(None),
            #[cfg(feature = "columnar")]
            suspect_tables: parking_lot::Mutex::new(suspect_tables),
            partition_captures: AtomicU64::new(0),
            promise_copy: parking_lot::Mutex::new(crate::engine::promise::CopyWriter::default()),
            write_taps: Arc::new(crate::engine::tap::WriteTaps::default()),
            applied_feed: Arc::new(crate::engine::applied::AppliedFeed::default()),
            index_feed_capacity: config.index_feed_capacity.max(1),
            text_index_batch: config.text_index_batch.max(1),
            text_index_retry: std::time::Duration::from_millis(config.text_index_retry_ms.max(1)),
            temporal_node_copies: config.temporal_node_copies,
            open_transactions: Arc::new(crate::engine::open_txns::OpenTransactions::default()),
            tree_set: Arc::new(crate::engine::tree_set::TreeSetGate::default()),
            catalog: parking_lot::Mutex::new(None),
            space,
            footprints,
            reaper,
            footprint_reclaim: parking_lot::Mutex::new(()),
            table_landed,
            flushes_release_journal,
            #[cfg(test)]
            fail_journal_purge: std::sync::atomic::AtomicBool::new(false),
            #[cfg(any(test, feature = "test-faults"))]
            on_cut_bound: parking_lot::Mutex::new(None),
            #[cfg(test)]
            on_tree_pinned: parking_lot::Mutex::new(None),
            #[cfg(test)]
            on_rows_kept: parking_lot::Mutex::new(None),
            #[cfg(test)]
            on_ranges_read: parking_lot::Mutex::new(None),
            #[cfg(any(test, feature = "test-faults"))]
            on_rebuild_cleared: parking_lot::Mutex::new(None),
            #[cfg(any(test, feature = "test-faults"))]
            on_rebuilt: parking_lot::Mutex::new(None),
            #[cfg(any(test, feature = "test-faults"))]
            on_content_given: parking_lot::Mutex::new(None),
            #[cfg(any(test, feature = "test-faults"))]
            on_table_dropped: parking_lot::Mutex::new(None),
            #[cfg(any(test, feature = "test-faults"))]
            catalog_trace: crate::engine::catalog_trace::CatalogTrace::default(),
            #[cfg(any(test, feature = "test-faults"))]
            node_reads: crate::engine::node_reads::NodeReadCounts::default(),
            #[cfg(any(test, feature = "test-faults"))]
            on_columnar_row: parking_lot::Mutex::new(None),
            #[cfg(all(feature = "columnar", any(test, feature = "test-faults")))]
            on_table_replaced: parking_lot::Mutex::new(None),
            #[cfg(any(test, feature = "test-faults"))]
            on_table_created: parking_lot::Mutex::new(None),
            #[cfg(any(test, feature = "test-faults"))]
            on_trees_pinned: parking_lot::Mutex::new(None),
            #[cfg(any(test, feature = "test-faults"))]
            on_snapshot_pinned: parking_lot::Mutex::new(None),
            #[cfg(test)]
            on_journalled: parking_lot::Mutex::new(None),
            #[cfg(test)]
            on_segment_found: parking_lot::Mutex::new(None),
            journal_keep_from: AtomicU64::new(if journal_owed { 0 } else { u64::MAX }),
            consumer_journal_floor: AtomicU64::new(if protections_pending { 0 } else { u64::MAX }),
            protections_pending: std::sync::atomic::AtomicBool::new(protections_pending),
            journal_holds,
            #[cfg(not(feature = "columnar"))]
            _unapplied_rows: unapplied_rows,
            decoded_logs: parking_lot::Mutex::new(rustc_hash::FxHashMap::default()),
            log_floors: parking_lot::Mutex::new(rustc_hash::FxHashMap::default()),
            decoded_memory: crate::engine::decoded_log::DecodedMemory::new(
                crate::engine::decoded_log::DEFAULT_DECODED_BYTES,
            ),
            group_history,
            me: std::sync::OnceLock::new(),
            opener,
            namespace_gates: namespace_gates::NamespaceGates::default(),
            closing: None,
            _directory_locks: directory_locks,
        };
        engine.drain_local_journal()?;
        // A store whose log is a consensus log releases it as its tables
        // land. A store without an endpoint that can hold a log has none; a
        // marker that cannot be read fails the open rather than be taken as
        // no binding.
        if engine.endpoints.iter().any(|ep| ep.is_oplog_eligible())
            && matches!(
                engine.consensus_binding()?,
                ConsensusBinding::Bound(_) | ConsensusBinding::Unnamed
            )
        {
            engine
                .flushes_release_journal
                .store(true, std::sync::atomic::Ordering::Release);
        }
        engine.acknowledge_lossless_repairs()?;
        Ok(engine.shared())
    }

    /// A repair that lost nothing owes only the tail the journal or the log
    /// replays, which the open has done by now: the trees stop owing its
    /// report. A lossy one stays owed until a rebuild restores it.
    fn acknowledge_lossless_repairs(&self) -> StorageResult<()> {
        for repair in &self.open_repairs {
            if !repair.is_lossy() {
                self.acknowledge_open_repair(repair.tree)?;
            }
        }
        #[cfg(feature = "columnar")]
        for set in self.coordinator.sets().namespace_sets() {
            let settled: Vec<String> = set
                .table_repairs()
                .lock()
                .iter()
                .filter(|repair| !repair.is_lossy())
                .map(|repair| repair.table.clone())
                .collect();
            for table in settled {
                acknowledge_table_repair(&set, &table)?;
            }
        }
        Ok(())
    }

    /// Each live `STORAGE COLUMNAR` table's write-pressure series, for an
    /// operations endpoint to render beside the process's other metrics. A
    /// table's series exists exactly while the table does.
    #[must_use]
    pub fn table_metrics(&self) -> &crate::engine::owned_metrics::TableMetrics {
        &self.table_metrics
    }

    /// The stored nodes of each label that has any, for an operations
    /// endpoint to render. A label whose last node is gone has no series.
    #[must_use]
    pub fn node_counts(&self) -> &crate::engine::owned_metrics::NodeCounts {
        &self.node_counts
    }

    /// The columnar tables of every open namespace whose tree an open
    /// repaired with loss and which still owe a rebuild from a checkpoint
    /// plus the journal, with their namespace. Empty in a build without
    /// columnar support.
    #[must_use]
    pub fn lossy_tables(&self) -> Vec<(NamespaceId, String)> {
        #[cfg(feature = "columnar")]
        {
            let mut out = Vec::new();
            for set in self.coordinator.sets().namespace_sets() {
                let Scope::Namespace(namespace) = set.scope() else {
                    continue;
                };
                out.extend(
                    set.table_repairs()
                        .lock()
                        .iter()
                        .map(|repair| (namespace, repair.table.clone())),
                );
            }
            out
        }
        #[cfg(not(feature = "columnar"))]
        Vec::new()
    }

    /// Let tree `id` stop owing the report of the repair an open ran on it,
    /// once its replay obligation is met: without it every later open hands
    /// the same report out again. `false` when no repair of the tree is owed.
    ///
    /// # Errors
    ///
    /// The tree cannot install the version without the report.
    fn acknowledge_open_repair(&self, id: TreeId) -> StorageResult<bool> {
        use lsm_tree::AbstractTree as _;
        let Some(repair) = self.open_repairs.iter().find(|r| r.tree == id) else {
            return Ok(false);
        };
        let acknowledged = self
            .tree_of(id)?
            .acknowledge_repair_report(repair.report.id)?;
        self.repairs.lock().restored.insert(id);
        Ok(acknowledged)
    }

    /// On a store with its own journal, fold what a member-local journal
    /// left (an open without a journal wrote it) into the trees, flush them
    /// and retire that journal: from here on the store's journal carries
    /// these records.
    fn drain_local_journal(&mut self) -> StorageResult<()> {
        if self.oplog.is_none() {
            return Ok(());
        }
        let Some(local) = self.local_journal.take() else {
            return Ok(());
        };
        drop(self.local_flusher.take());
        // The trees' flushes sync only the store's journal: the local one is
        // synced first, so no table takes an entry it could still lose.
        local.sync()?;
        let attempt = self.footprints.flush_attempt();
        // Set only by a table the limit refused before it was installed,
        // which is the one failure known to have changed nothing: any other,
        // an install of unknown outcome above all, fails the open.
        let refused = std::cell::Cell::new(false);
        match local.compact(
            || self.trees_with_closing(),
            || self.next_seqno(),
            |_, tree| {
                self.flush_memtables(tree).inspect_err(|e| {
                    refused.set(matches!(e, StorageError::CapacityExhausted { .. }));
                })
            },
        ) {
            // Every tree now covers it durably, so a later open has nothing
            // to replay and no journal to drain again.
            Ok(()) => {
                drop(attempt);
                local.retire(&self.footprints)
            }
            // Its records are replayed and synced: the journal stays as it
            // is, no longer written, until an open finds room to drain it.
            // Replayed again beside newer records of the store's journal,
            // each keeps its own seqno, so the newer one still wins.
            Err(e) if refused.get() => {
                tracing::warn!(error = %e, "the member-local journal is kept: no room to drain it");
                attempt.failed();
                // Written no longer, and still what says which local entries
                // the trees hold: a checkpoint carries that bound.
                self.local_journal = Some(local);
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    /// The free-space guard: new writes are refused while it is paused, and
    /// a layer that writes ahead of the engine (a consensus log) checks it
    /// first.
    pub fn space(&self) -> &Arc<crate::engine::space::SpaceGuard> {
        &self.space
    }

    /// The owned footprint of every endpoint with a hard limit.
    pub fn footprints(&self) -> &crate::engine::footprint::Footprints {
        &self.footprints
    }

    /// Change the hard limit of endpoint `endpoint_id` without a restart, and
    /// its recovery reserve (`None`:
    /// [`default_recovery_reserve`](crate::engine::config::default_recovery_reserve)). A raised
    /// limit admits writes at once. A limit below what the endpoint holds
    /// deletes nothing: it is pending, client writes are refused and the
    /// store's own growth is held to what it holds plus the reserve until
    /// reclamation brings it under the limit.
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidConfig`] for an unknown endpoint, a limit of
    /// `0` or below [`crate::engine::config::MIN_HARD_LIMIT_BYTES`], or an
    /// endpoint opened without a hard limit: the files it writes are not
    /// charged, so a limit there takes a restart with it configured.
    pub fn set_hard_limit(
        &self,
        endpoint_id: &str,
        limit: u64,
        reserve: Option<u64>,
    ) -> StorageResult<()> {
        if limit == 0 {
            return Err(StorageError::InvalidConfig(
                "a hard limit of 0 removes the limit, which takes a restart".into(),
            ));
        }
        if limit < crate::engine::config::MIN_HARD_LIMIT_BYTES {
            return Err(StorageError::InvalidConfig(format!(
                "a hard limit of {limit} bytes is below the supported minimum of {} bytes",
                crate::engine::config::MIN_HARD_LIMIT_BYTES
            )));
        }
        let footprint = self.footprints.get(endpoint_id).ok_or_else(|| {
            StorageError::InvalidConfig(format!(
                "endpoint {endpoint_id:?} has no hard limit to change: one is set in its \
                 configuration and takes effect at the next open"
            ))
        })?;
        let reserve = reserve.unwrap_or(crate::engine::config::default_recovery_reserve(limit));
        footprint.set_limit(limit, reserve);
        // The flushes that land on it fit a new reserve; the monitor judges
        // the memtables against it at once.
        self.flush_thresholds.refresh();
        self.coordinator.flush_trigger().wrote_unmeasured();
        tracing::info!(
            endpoint = endpoint_id,
            hard_limit_bytes = limit,
            recovery_reserve_bytes = footprint.reserve(),
            pending = footprint.pending_limit().is_some(),
            "endpoint hard limit changed"
        );
        Ok(())
    }

    /// Admit a client write of `mutations` before anything of it is written:
    /// the free-space reserve of the volumes, then the owned footprint of
    /// every endpoint with a hard limit, which must hold its journal entry. A
    /// refusal on the footprint starts
    /// the reclamation that can make room: a flush of the memtables and the
    /// removal of journal segments the trees then cover.
    ///
    /// # Errors
    ///
    /// [`StorageError::OutOfSpace`] below the free-space reserve,
    /// [`StorageError::CapacityExhausted`] when the write does not fit the
    /// footprint.
    pub fn admit_write(
        &self,
        mutations: &[Mutation],
    ) -> StorageResult<crate::engine::footprint::Admitted> {
        self.admit_by(
            mutations,
            crate::engine::footprint::Admit::Client,
            |bytes, class| self.footprints.admit(bytes, class),
        )
    }

    /// Admit `proposal` as a write of `class` before it is handed to the
    /// group's log, whose record of it takes at most `record` bytes: the
    /// free-space reserve, then the owned footprint of every endpoint with a
    /// hard limit, the log's by what the log grows by, reclaiming once before
    /// a refusal. The returned admission holds the room until it drops, which
    /// the leader keeps until the log answers for the entry: a log append
    /// that met a limit inside its write would stop consensus on this member.
    ///
    /// # Errors
    ///
    /// [`StorageError::OutOfSpace`] below the free-space reserve,
    /// [`StorageError::CapacityExhausted`] when the write does not fit the
    /// footprint.
    pub fn admit_proposal(
        &self,
        proposal: &coordinode_core::txn::proposal::RaftProposal,
        record: u64,
        class: crate::engine::footprint::Admit,
    ) -> StorageResult<crate::engine::footprint::Admitted> {
        self.admit_by(&proposal.mutations, class, |bytes, class| {
            match self.space.log_room() {
                Some(room) => self.footprints.admit_to_log(
                    bytes,
                    class,
                    &room,
                    &[(crate::oplog::LogWrite::Proposal(proposal.id), record)],
                    false,
                ),
                None => self.footprints.admit(bytes, class),
            }
        })
    }

    /// The free-space reserve, then the footprints as `admit` asks them for
    /// the size of `mutations` and the class it is admitted as, reclaiming
    /// once when they refuse.
    fn admit_by(
        &self,
        mutations: &[Mutation],
        class: crate::engine::footprint::Admit,
        admit: impl Fn(
            u64,
            crate::engine::footprint::Admit,
        ) -> StorageResult<crate::engine::footprint::Admitted>,
    ) -> StorageResult<crate::engine::footprint::Admitted> {
        let class = class.on_this_thread();
        match class {
            crate::engine::footprint::Admit::Client => self.space.admit_free_space()?,
            crate::engine::footprint::Admit::Recovery => {
                self.space.admit_free_space_recovery()?;
            }
        }
        if self.footprints.is_empty() {
            return Ok(crate::engine::footprint::Admitted::default());
        }
        // Sized only under a hard limit, which needs it anyway: the size
        // also spends the free-space headroom then.
        let bytes = crate::engine::footprint::write_footprint(mutations);
        self.space.spend(bytes);
        self.admit_or_reclaim(|| admit(bytes, class))
    }

    /// Admit, on the owned footprint, a write of the partitions `parts` that
    /// adds about `bytes`: the store's own metadata (Schema, Raft) as a
    /// recovery record, which may use the reserve, anything else as a client
    /// write.
    ///
    /// # Errors
    ///
    /// [`StorageError::CapacityExhausted`] when the write does not fit.
    pub(crate) fn admit_partition_write(
        &self,
        parts: impl IntoIterator<Item = Partition, IntoIter: Clone>,
        bytes: u64,
    ) -> StorageResult<crate::engine::footprint::Admitted> {
        use crate::engine::footprint::Admit;
        if self.footprints.is_empty() {
            return Ok(crate::engine::footprint::Admitted::default());
        }
        let class = if parts.into_iter().all(|part| {
            matches!(
                part,
                Partition::Schema | Partition::Deployment | Partition::Raft
            )
        }) {
            Admit::Recovery
        } else {
            Admit::Client.on_this_thread()
        };
        self.admit_footprint(bytes, class)
    }

    /// Admit `bytes` on every capped endpoint as `class`, reclaiming once
    /// when they do not fit.
    fn admit_footprint(
        &self,
        bytes: u64,
        class: crate::engine::footprint::Admit,
    ) -> StorageResult<crate::engine::footprint::Admitted> {
        self.admit_or_reclaim(|| self.footprints.admit(bytes, class))
    }

    /// What `admit` answers, asked again after one reclamation when it
    /// refuses.
    fn admit_or_reclaim(
        &self,
        admit: impl Fn() -> StorageResult<crate::engine::footprint::Admitted>,
    ) -> StorageResult<crate::engine::footprint::Admitted> {
        if let Ok(admitted) = admit() {
            return Ok(admitted);
        }
        self.reclaim_footprint();
        // What the reclamation freed admits the write at once; what it could
        // not leaves the refusal standing, with the footprint as it is now.
        let admitted = admit()?;
        self.footprints.refusal_overcome();
        Ok(admitted)
    }

    /// The cached write-pressure verdict (two relaxed atomic loads): the
    /// worse of the per-partition table verdict the compaction monitor
    /// latches and the memtable verdict the flush monitor latches. `Stop`
    /// means new client writes should be rejected (retryable) until
    /// compaction or flushes drain; nothing in the engine sleeps on it.
    #[must_use]
    pub fn write_pressure(&self) -> WritePressure {
        let tables = self
            .write_pressure
            .load(std::sync::atomic::Ordering::Relaxed);
        let memtables = self
            .memtable_pressure
            .load(std::sync::atomic::Ordering::Relaxed);
        WritePressure::from_u8(tables.max(memtables))
    }

    /// Test-only override of the cached pressure tier (the production value
    /// is latched by the compaction monitor, which is timing-dependent).
    #[cfg(test)]
    pub(crate) fn force_write_pressure(&self, tier: u8) {
        self.write_pressure
            .store(tier, std::sync::atomic::Ordering::Relaxed);
    }

    /// Partition trees that were structurally repaired during this open, with
    /// the replay obligation each repair left behind. Empty on a clean open.
    ///
    /// A caller running WAL-replay-repair (the embedded repair orchestrator)
    /// must treat any entry whose scope is not
    /// [`TailOnly`](lsm_tree::WalReplayScope::TailOnly) as a partition to
    /// rebuild from a checkpoint plus oplog replay: its tree opens and reads
    /// cleanly, but block salvage dropped the key ranges in
    /// [`OpenRepair::report`]`.lost_coverage`.
    #[must_use]
    pub fn open_repairs(&self) -> &[OpenRepair] {
        &self.open_repairs
    }

    /// Those of [`Self::open_repairs`] that lost something no rebuild has
    /// restored since.
    pub fn owed_open_repairs(&self) -> Vec<&OpenRepair> {
        let marks = self.repairs.lock();
        self.open_repairs
            .iter()
            .filter(|repair| repair.is_lossy() && !marks.restored.contains(&repair.tree))
            .collect()
    }

    /// Whether a read of tree `id` can still be asked for: a namespace
    /// dropped since the damage was found owes nothing, though its files, or
    /// the intent to rebuild one, may still be there.
    ///
    /// # Errors
    ///
    /// The deployment's records cannot be read.
    pub fn serves_tree(&self, id: TreeId) -> StorageResult<bool> {
        match id.scope {
            Scope::System => Ok(true),
            Scope::Namespace(namespace) => namespace_open::live_at(
                self.system_tree(Partition::Deployment)?,
                namespace,
                lsm_tree::SeqNo::MAX,
            ),
        }
    }

    /// Refuse a store owed a rebuild to a caller that runs none
    /// ([`Self::owes_a_rebuild`]): what its trees answer may lack rows they
    /// lost, with nothing in the answer to tell.
    ///
    /// # Errors
    ///
    /// [`StorageError::RebuildOwed`], or what is owed cannot be read.
    pub fn refuse_owed_rebuild(&self) -> StorageResult<()> {
        if self.owes_a_rebuild()? {
            return Err(StorageError::RebuildOwed {
                path: self.data_dir.display().to_string(),
            });
        }
        Ok(())
    }
}

impl StorageEngine {
    /// The namespace's `STORAGE COLUMNAR` table registry.
    #[cfg(feature = "columnar")]
    fn columnar(&self) -> StorageResult<&Arc<crate::columnar::ColumnarTableRegistry>> {
        let bound = self.bound()?;
        bound.set.columnar().ok_or_else(|| {
            StorageError::InvalidConfig(format!("{} holds no table registry", bound.namespace))
        })
    }

    /// The write-pressure verdict a write to `STORAGE COLUMNAR` table
    /// `table_id` meets: the worse of the table's own (its L0 height and
    /// compaction debt, latched by the compaction monitor) and the memtables'
    /// shared one. The partitions' verdict does not hold the table's writes
    /// back, nor does the table's hold theirs. `Stop` means its writes should
    /// be rejected (retryable) until compaction or flushes drain.
    #[cfg(feature = "columnar")]
    #[must_use]
    pub fn columnar_write_pressure(&self, table_id: &str) -> WritePressure {
        let table = self
            .columnar()
            .map_or(0, |registry| registry.pressure(table_id));
        let memtables = self
            .memtable_pressure
            .load(std::sync::atomic::Ordering::Relaxed);
        WritePressure::from_u8(table.max(memtables))
    }

    /// The columnar tables whose tree an open repaired with loss and which
    /// still owe a rebuild from a checkpoint plus the journal, by id. Empty
    /// in a build without columnar support.
    #[must_use]
    pub fn lossy_table_repairs(&self) -> Vec<String> {
        #[cfg(feature = "columnar")]
        {
            self.set().map_or_else(
                |_| Vec::new(),
                |set| {
                    set.table_repairs()
                        .lock()
                        .iter()
                        .map(|repair| repair.table.clone())
                        .collect()
                },
            )
        }
        #[cfg(not(feature = "columnar"))]
        Vec::new()
    }

    /// Let `table`'s tree stop owing the report of the repair an open ran on
    /// it, once what it lost is restored. `false` when none is owed.
    #[cfg(feature = "columnar")]
    fn acknowledge_table_repair(&self, table: &str) -> StorageResult<bool> {
        acknowledge_table_repair(self.set()?, table)
    }

    /// Create (or open if it already exists) the columnar tree for a
    /// `STORAGE COLUMNAR` table, returning a handle to it. Idempotent.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Engine`] if the tree cannot be opened.
    #[cfg(feature = "columnar")]
    pub fn create_columnar_table(&self, table_id: &str) -> StorageResult<lsm_tree::AnyTree> {
        let _held = self.hold_tree_set();
        self.open_columnar_table(table_id).map(|(tree, _, _)| tree)
    }

    /// The namespace's table registry, for a transaction to come back to its
    /// tables' trees by: the set it belongs to may be closed meanwhile.
    #[cfg(feature = "columnar")]
    pub(crate) fn table_registry(
        &self,
    ) -> StorageResult<std::sync::Weak<crate::columnar::ColumnarTableRegistry>> {
        self.columnar().map(Arc::downgrade)
    }

    /// The id of the tree that holds the rows of the `STORAGE COLUMNAR`
    /// table `table` as the catalog declares it now: the table's name and its
    /// label's identity, or the name alone for one the catalog does not have.
    /// A statement asks by the identity its view has
    /// ([`Self::columnar_for_each`]) instead.
    ///
    /// # Errors
    ///
    /// The catalog cannot be read.
    #[cfg(feature = "columnar")]
    pub fn table_tree_id(&self, table: &str) -> StorageResult<String> {
        Ok(match crate::engine::table_trees::live_label(self, table)? {
            Some(label) => crate::columnar::tree_id(table, label),
            None => table.to_owned(),
        })
    }

    /// Create the tree `table_id` for a transaction declaring its table,
    /// which holds the set of trees, and return its stamp: the timestamp it
    /// was created at in this process. `replaces` is the tree and the
    /// identity of the table the transaction drops under the name. The
    /// transaction keeps the stamp, so
    /// its rows go into that tree and into no other made under the name. No
    /// handle of the tree is kept: a drop of the table waits for every one.
    ///
    /// # Errors
    ///
    /// As [`crate::columnar::ColumnarTableRegistry::create_undecided`].
    #[cfg(feature = "columnar")]
    pub(crate) fn create_undecided_table(
        &self,
        table_id: &str,
        replaces: Option<(&str, coordinode_core::schema::label_id::LabelId)>,
    ) -> StorageResult<lsm_tree::SeqNo> {
        let table = crate::columnar::table_of_tree(table_id);
        let registry = self.columnar()?;
        let declared = || crate::engine::table_trees::declared_label(self, table);
        let created_at = || self.next_seqno();
        let on_create = |tree: &lsm_tree::AnyTree| self.start_table_coverage(tree);
        let created_at = if self.applies_group_log() {
            registry.create_beside(table_id, replaces, declared, created_at, on_create)?
        } else {
            registry.create_undecided(table_id, replaces, declared, created_at, on_create)?
        };
        // Taken once, and called with its lock given back: what it runs may
        // create a table itself.
        #[cfg(any(test, feature = "test-faults"))]
        {
            let hook = self.on_table_created.lock().take();
            if let Some(mut hook) = hook {
                hook();
            }
        }
        Ok(created_at)
    }

    /// Whether the store applies a group's log: its state machine has opened.
    #[cfg(feature = "columnar")]
    pub(crate) fn applies_group_log(&self) -> bool {
        self.raft_bound.lock().is_some()
    }

    /// Have the tree `table_id` of the table a unit being applied declares,
    /// and return its stamp; [`Self::table_declared`] follows once the
    /// declaration has landed.
    ///
    /// # Errors
    ///
    /// The tree cannot be made.
    #[cfg(feature = "columnar")]
    fn provide_table(&self, table_id: &str) -> StorageResult<u64> {
        self.columnar()?.provide(
            table_id,
            || self.next_seqno(),
            |tree| self.start_table_coverage(tree),
        )
    }

    /// The declaration of the table whose tree is `table_id`, stamped
    /// `stamp`, has landed.
    #[cfg(feature = "columnar")]
    fn table_declared(&self, table_id: &str, stamp: u64) -> StorageResult<()> {
        self.columnar()?.decide(table_id, stamp);
        Ok(())
    }

    /// The tree of `table_id`, created on first use, with the table's own
    /// write-pressure tier and the tree's stamp.
    #[cfg(feature = "columnar")]
    fn open_columnar_table(&self, table_id: &str) -> StorageResult<(lsm_tree::AnyTree, u8, u64)> {
        self.columnar()?.open_judged(
            table_id,
            || self.next_seqno(),
            |tree| self.start_table_coverage(tree),
        )
    }

    /// Start the coverage record of a table's `tree` made just now. The table
    /// holds none of the entries journalled before it existed (those belonged
    /// to a dropped table of the same name, if any), so on a journalled
    /// engine it gets a coverage base at the journal's next index, made
    /// durable before any row can reach it. On a member of a group the base is
    /// where the trees were last bound to the group's log: the applies stand
    /// at it or past it, and no entry before them wrote to a table that was
    /// not there. The caller holds the registry's lock.
    #[cfg(feature = "columnar")]
    fn start_table_coverage(&self, tree: &lsm_tree::AnyTree) -> StorageResult<()> {
        let Some(oplog) = &self.oplog else {
            let bound = self.raft_bound.lock().clone();
            if let Some(RaftPosition { next, payload }) = bound {
                tree.insert(
                    Domain::Raft.base_key(),
                    coverage::encode_base(next, &payload),
                    self.next_seqno(),
                );
                self.flush_memtables(tree)?;
            }
            return Ok(());
        };
        // Every row for this table is journalled only after its writer got
        // the tree, which the registry lock prevents, so each of them gets an
        // index at or above `next`. Other commits appending meanwhile touch
        // other trees.
        let next = oplog
            .lock()
            .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?
            .next_index();
        tree.insert(
            Domain::Journal.base_key(),
            coverage::encode_base(next, &[]),
            self.next_seqno(),
        );
        // The journal first, as before any flush: the base covers entries of
        // other commits, and one the journal lost under it would have its
        // index given to a row this table then never replays.
        crate::engine::oplog_journal::sync_journal(oplog)?;
        tree.flush_active_memtable(0)?;
        tree.persist_flushes()?;
        Ok(())
    }

    /// Handle to the existing `STORAGE COLUMNAR` table tree `table_id`
    /// ([`Self::table_tree_id`]), or `None` if no such tree is registered on
    /// this node.
    #[cfg(feature = "columnar")]
    pub fn columnar_table_tree(&self, table_id: &str) -> Option<lsm_tree::AnyTree> {
        self.columnar().ok()?.get(table_id)
    }

    /// Drop the `STORAGE COLUMNAR` table tree `table_id`: release its handle
    /// and delete its on-disk directory. Idempotent.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Engine`] if the directory removal fails.
    #[cfg(feature = "columnar")]
    pub fn drop_columnar_table(&self, table_id: &str) -> StorageResult<()> {
        let _held = self.hold_tree_set();
        self.columnar()?.drop_table(table_id)
    }

    /// Remove the table trees a crash left when it cut a drop or a
    /// replacement of a table short: the old tree of one that committed, the
    /// new one of a replacement that did not. The catalog of a store outside
    /// a group is whole once the store is open, so it tells which those are.
    /// Nothing is removed from a group's member, whose catalog may still have
    /// the commit ahead of it in the group's log, nor while a rebuild is
    /// owed, for a salvaged catalog may have lost a declaration.
    ///
    /// # Errors
    ///
    /// The catalog cannot be read, or a directory cannot be removed: what is
    /// left is not read, and the next call removes it.
    #[cfg(feature = "columnar")]
    pub fn remove_left_tables(&self) -> StorageResult<()> {
        if self.group_history || self.raft_fence().is_some() || !self.pending_rebuilds()?.is_empty()
        {
            return Ok(());
        }
        let _held = self.hold_tree_set();
        let registry = self.columnar()?;
        let left =
            registry.left_over(|name| crate::engine::table_trees::declared_table(self, name))?;
        if !left.is_empty() {
            // Rows go only once a crash cannot take their table's drop back.
            self.sync_applied()?;
        }
        for (tree, stamp) in left {
            registry.drop_stamped(&tree, stamp)?;
        }
        Ok(())
    }

    /// The tree of a table whose drop committed is removed.
    #[cfg(feature = "columnar")]
    pub(crate) fn table_dropped(&self) {
        #[cfg(any(test, feature = "test-faults"))]
        if let Some(hook) = self.on_table_dropped.lock().as_mut() {
            hook();
        }
    }

    /// Insert a row `(key, value)` into a `STORAGE COLUMNAR` table's tree at
    /// `seqno`, creating the tree on first use. The engine transposes rows to
    /// columnar blocks at flush and reconstructs them on read. The call is
    /// one operation on the set of trees; an operation writing many rows
    /// holds the set once and writes them with [`Self::columnar_insert_held`].
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Engine`] if the tree cannot be opened.
    #[cfg(feature = "columnar")]
    pub fn columnar_insert(
        &self,
        table_id: &str,
        key: Vec<u8>,
        value: Vec<u8>,
        seqno: lsm_tree::SeqNo,
    ) -> StorageResult<()> {
        let held = self.hold_tree_set();
        self.columnar_insert_held(&held, table_id, key, value, seqno)
    }

    /// [`Self::columnar_insert`] within an operation that holds the set of
    /// trees as `_held` from its first row until its last.
    ///
    /// # Errors
    ///
    /// As [`Self::columnar_insert`].
    #[cfg(feature = "columnar")]
    pub fn columnar_insert_held(
        &self,
        _held: &crate::engine::tree_set::TreeSetHold,
        table_id: &str,
        key: Vec<u8>,
        value: Vec<u8>,
        seqno: lsm_tree::SeqNo,
    ) -> StorageResult<()> {
        let (tree, table_tier, _) = self.open_columnar_table(table_id)?;
        self.insert_columnar_row(table_id, &tree, table_tier, key, value, seqno)
    }

    /// [`Self::columnar_insert`] into `tree`, the table's tree already open,
    /// with its write-pressure tier `table_tier`.
    #[cfg(feature = "columnar")]
    fn insert_columnar_row(
        &self,
        table_id: &str,
        tree: &lsm_tree::AnyTree,
        table_tier: u8,
        key: Vec<u8>,
        value: Vec<u8>,
        seqno: lsm_tree::SeqNo,
    ) -> StorageResult<()> {
        // Journal the row at its commit_ts BEFORE applying it to the tree
        // memtable, so a write that reached the retained oplog survives a crash
        // and is replayed on the next open. Columnar rows live outside the
        // Partition keyspace, so they carry a table-id-tagged ColumnarInsert op
        // routed back to the table registry on recovery, and the table's own
        // tree records its coverage. An engine without a journal of its own
        // keeps the row as far as the tree's flush does.
        // Under slowdown a row waits its turn at the write rate, as a commit
        // does; the stop tier refuses the statement before its first row.
        let memtable_tier = self
            .memtable_pressure
            .load(std::sync::atomic::Ordering::Relaxed);
        if WritePressure::from_u8(table_tier.max(memtable_tier)) == WritePressure::Slowdown {
            let delay = self.write_slowdown_delay((key.len() + value.len()) as u64);
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
        }
        let index = match &self.oplog {
            Some(oplog) => {
                let mut guard = oplog
                    .lock()
                    .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?;
                Some(guard.append_columnar(self.namespace(), table_id, &key, &value, seqno)?)
            }
            None => None,
        };
        let mark = index.map(coverage::Mark::of_journal);
        let (added, memtable) = apply_columnar_rows(tree, [(key, value)], seqno, mark)?;
        // A table's tree lands where the node partition's does.
        self.coordinator
            .flush_trigger()
            .wrote(tree, Partition::Node, added, memtable);
        if let (Some(index), Some(coverage)) = (index, &self.coverage) {
            coverage.note_table_marker(self.namespace(), table_id, index);
            self.note_applied(coverage, index);
        }
        #[cfg(any(test, feature = "test-faults"))]
        if let Some(hook) = self.on_columnar_row.lock().as_mut() {
            hook();
        }
        Ok(())
    }

    /// End a write statement on a `STORAGE COLUMNAR` table: its rows are
    /// durable when this returns. With a journal they are already, as any
    /// commit's, and the flush manager flushes the table's memtable under the
    /// partitions' triggers. Without one the table's memtable is flushed now,
    /// the only copy its rows have. A no-op if the table has no tree.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Engine`] if the flush fails.
    #[cfg(feature = "columnar")]
    pub fn finish_columnar_statement(&self, table_id: &str) -> StorageResult<()> {
        if self.oplog.is_some() {
            return Ok(());
        }
        self.flush_columnar_table(table_id)
    }

    /// Flush one `STORAGE COLUMNAR` table's memtables durably, the journal
    /// synced first, while the table lives. A no-op if the table has no tree
    /// or its drop has taken it.
    #[cfg(feature = "columnar")]
    pub(crate) fn flush_columnar_table(&self, table_id: &str) -> StorageResult<()> {
        self.columnar()?
            .with_live(table_id, |tree| self.flush_memtables(tree))
            .unwrap_or(Ok(()))
    }

    /// Scan every row of the `STORAGE COLUMNAR` table tree `table_id`
    /// ([`Self::table_tree_id`]) visible at `snapshot`, returned as
    /// `(key, value)` byte pairs in key order. Empty if there is no such tree.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Engine`] on a block read / decode failure.
    #[cfg(feature = "columnar")]
    pub fn columnar_scan(
        &self,
        table_id: &str,
        snapshot: lsm_tree::SeqNo,
    ) -> StorageResult<Vec<(Vec<u8>, Vec<u8>)>> {
        use lsm_tree::table::columnar::{COL_SEQNO, COL_USER_KEY, COL_VALUE, COL_VALUE_TYPE};

        let Some(tree) = self.columnar()?.get(table_id) else {
            return Ok(Vec::new());
        };
        // Tree-level projected columnar scan: segment selection, MVCC
        // visibility, delete-bitmap masking, and cross-segment merge run
        // inside the engine on the vectorized batch path. Full-row readback
        // projects all four intrinsic columns; a projected/predicate-pushed
        // variant narrows this list instead of decoding whole rows.
        let mut out = Vec::new();
        // Unbounded, which keeps the engine's zero-copy path for an
        // all-visible segment; the table's coverage record is dropped by key.
        for batch in tree.columnar_scan(
            &[COL_USER_KEY, COL_SEQNO, COL_VALUE_TYPE, COL_VALUE],
            None,
            snapshot,
            ..,
        )? {
            let batch = batch?;
            out.extend(
                crate::columnar::columnar_batch_rows(&batch)?
                    .into_iter()
                    .filter(|(key, _)| !coverage::is_reserved(key)),
            );
        }
        Ok(out)
    }

    /// The rows of the table `table`, declared as `label` in the reader's
    /// view, that [`Self::columnar_scan`] of its tree would return, handed to
    /// `visit` in key order one engine batch at a time and never collected
    /// beyond a batch. A row written whole, as a table's rows are, is lent
    /// from the batch it came in, not copied; the batch is charged to `budget`
    /// before its rows are taken and while they are visited, and each row
    /// counts one unit of its work. A transaction reads through
    /// [`Transaction::table_for_each`](crate::engine::transaction::Transaction::table_for_each),
    /// which adds the rows it staged itself.
    ///
    /// # Errors
    ///
    /// [`StorageError::TableTreeMissing`] when the table has no tree here: a
    /// declared table without rows has an empty one, so its rows are gone.
    /// Otherwise a block read or decode failure, the budget's refusal, or the
    /// first error of `visit`.
    #[cfg(feature = "columnar")]
    pub fn columnar_for_each<E>(
        &self,
        (table, label): (&str, coordinode_core::schema::label_id::LabelId),
        snapshot: lsm_tree::SeqNo,
        budget: &coordinode_core::budget::QueryBudget,
        mut visit: impl FnMut(&[u8], &[u8]) -> Result<(), E>,
    ) -> Result<(), E>
    where
        E: From<StorageError> + From<coordinode_core::budget::BudgetStop>,
    {
        use lsm_tree::table::columnar::{
            COL_SEQNO, COL_USER_KEY, COL_VALUE, COL_VALUE_TYPE, column_batch_into_entries,
        };

        let tree = self
            .columnar()?
            .get(&crate::columnar::tree_id(table, label))
            .ok_or_else(|| StorageError::TableTreeMissing {
                table: table.to_owned(),
            })?;
        for batch in tree
            .columnar_scan(
                &[COL_USER_KEY, COL_SEQNO, COL_VALUE_TYPE, COL_VALUE],
                None,
                snapshot,
                ..,
            )
            .map_err(StorageError::from)?
        {
            let batch = batch.map_err(StorageError::from)?;
            // The engine made the batch within its own bound
            // (`columnar_scan_budget`) and hands it over here. It is the
            // reader's from now on, paid for before anything is made of it
            // and until the last row, a view into it, is gone: the charge is
            // declared first, so it is dropped last.
            let _batch = budget.reserve(crate::columnar::batch_room(&batch))?;
            // What is rebuilt is paid for above, so its count is not read.
            let rows = column_batch_into_entries(batch, &mut 0).map_err(StorageError::from)?;
            for row in &rows {
                let key = &row.key.user_key;
                if coverage::is_reserved(key) {
                    continue;
                }
                budget.work(1)?;
                visit(key, &row.value)?;
            }
        }
        Ok(())
    }

    /// Every `STORAGE COLUMNAR` table, by the id of its tree in force, with
    /// its rows visible at `snapshot`, in id order: the columnar half of a
    /// whole-store snapshot. The catalog at `snapshot` tells which those are:
    /// the tree of a table dropped or replaced by then is left out, as is one
    /// not declared yet. Empty in a build without columnar support.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Engine`] on a block read / decode failure.
    pub fn columnar_tables_at(
        &self,
        snapshot: lsm_tree::SeqNo,
    ) -> StorageResult<Vec<ColumnarTable>> {
        #[cfg(feature = "columnar")]
        {
            use crate::columnar::{Declared, table_of_tree, tree_id};

            let mut tables = Vec::new();
            let registry = self.columnar()?;
            let schema = self.tree_of(self.tree_id(Partition::Schema))?;
            for table_id in registry.table_ids() {
                let table = table_of_tree(&table_id);
                let in_force = match crate::engine::table_trees::declared_table_at(
                    &schema, table, snapshot,
                )? {
                    Declared::Table(label) => tree_id(table, label) == table_id,
                    Declared::NoTable => false,
                    // Nothing tells whose the rows are.
                    Declared::Unbound => table == table_id,
                };
                if !in_force {
                    continue;
                }
                let rows = self.columnar_scan(&table_id, snapshot)?;
                tables.push((table_id, rows));
            }
            Ok(tables)
        }
        #[cfg(not(feature = "columnar"))]
        {
            let _ = snapshot;
            Ok(Vec::new())
        }
    }

    /// Make the `STORAGE COLUMNAR` tables exactly `tables`: a table not
    /// listed is dropped, a listed one holds only its listed rows (sorted by
    /// key, as [`Self::columnar_tables_at`] returns them). The installing half
    /// of a whole-store snapshot. A reader finds what a table held before or
    /// its listed rows, never a part of them, and a failure leaves a table it
    /// did not come to as it was. Each table refuses every view up to its
    /// replacement, as a replaced partition does, until
    /// [`Deployment::serve_replaced_trees`] finds which of them it holds.
    ///
    /// `position_of` tells where in the group's log the listed rows of a
    /// table stand: one past the last entry they hold, and that entry's log
    /// id. It is recorded with the rows, so a member stopped before the rest
    /// of the snapshot is in place knows the table is ahead of the others.
    /// `None` for rows that come with no position.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Engine`] if a tree cannot be dropped, created
    /// or written, and [`StorageError::InvalidConfig`] when rows arrive for a
    /// build without columnar support.
    pub fn replace_columnar_tables<'p>(
        &self,
        tables: Vec<ColumnarTable>,
        position_of: impl Fn(&str) -> Option<(u64, &'p [u8])>,
    ) -> StorageResult<()> {
        #[cfg(feature = "columnar")]
        {
            let registry = self.columnar()?;
            let keep: std::collections::HashSet<&str> =
                tables.iter().map(|(id, _)| id.as_str()).collect();
            for table_id in registry.table_ids() {
                if !keep.contains(table_id.as_str()) {
                    registry.drop_table(&table_id)?;
                }
            }
            // From the first replacement on, as with a partition's tree: no
            // view the log settled is served until the tables' floors come
            // down to it.
            if !tables.is_empty() {
                self.trees_owed_at
                    .store(0, std::sync::atomic::Ordering::Release);
                self.pending_commits().note_settled(0);
            }
            // What a member's tables were owed goes with the rows it was
            // owed for.
            let owed = if self.oplog.is_some() || tables.is_empty() {
                RebuildIntents::default()
            } else {
                read_rebuild_intents(&self.data_dir)?
            };
            for (table_id, rows) in &tables {
                let replace = |tree: &lsm_tree::AnyTree| {
                    crate::columnar::replace_columnar_rows(tree, rows, position_of(table_id))?;
                    #[cfg(any(test, feature = "test-faults"))]
                    if let Some(hook) = self.on_table_replaced.lock().as_mut() {
                        hook();
                    }
                    // The floor the install set, into the record it carried.
                    coverage::write_replaced(tree, self.next_seqno());
                    if self.oplog.is_some() {
                        self.start_table_coverage(tree)
                    } else {
                        self.flush_memtables_in_order(tree)
                    }
                };
                // A tree made here is reached by nobody before it holds its
                // rows; one that is there takes them in one step.
                let mut made = false;
                let tree = registry.create_or_open_with(table_id, self.next_seqno(), |tree| {
                    made = true;
                    replace(tree)
                })?;
                if !made {
                    replace(&tree)?;
                }
                if self.oplog.is_none() {
                    self.acknowledge_table_repair(table_id)?;
                    if owed.has_table(self.namespace(), table_id) {
                        let target = RebuildTarget::Table(self.namespace(), table_id);
                        remove_rebuild_intent(&self.data_dir, target, &self.footprints)?;
                    }
                }
            }
            Ok(())
        }
        #[cfg(not(feature = "columnar"))]
        {
            // Nothing is written, so no position is asked for.
            drop(position_of);
            if tables.is_empty() {
                Ok(())
            } else {
                Err(StorageError::InvalidConfig(
                    "snapshot carries STORAGE COLUMNAR tables; this build has no columnar support"
                        .into(),
                ))
            }
        }
    }

    /// Drop every `STORAGE COLUMNAR` table: the start of installing a
    /// whole-store image table by table ([`Self::reset_columnar_table`],
    /// [`Self::append_columnar_rows`]).
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Engine`] if a tree cannot be dropped.
    pub fn clear_columnar_tables(&self) -> StorageResult<()> {
        #[cfg(feature = "columnar")]
        {
            let registry = self.columnar()?;
            for table_id in registry.table_ids() {
                registry.drop_table(&table_id)?;
            }
        }
        Ok(())
    }

    /// Create `table_id` empty, dropping a table of that name: a table of a
    /// whole-store image, its rows following through
    /// [`Self::append_columnar_rows`].
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Engine`] if the tree cannot be dropped or
    /// created, and [`StorageError::InvalidConfig`] in a build without
    /// columnar support.
    pub fn reset_columnar_table(&self, table_id: &str) -> StorageResult<()> {
        #[cfg(feature = "columnar")]
        {
            self.columnar()?.drop_table(table_id)?;
            self.open_columnar_table(table_id).map(drop)
        }
        #[cfg(not(feature = "columnar"))]
        {
            Err(StorageError::InvalidConfig(format!(
                "the image carries STORAGE COLUMNAR table {table_id}; this build has no \
                 columnar support"
            )))
        }
    }

    /// Write `rows` (sorted by key, each above the last written) into
    /// `table_id`, which [`Self::reset_columnar_table`] created.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Engine`] if the tree cannot be opened or
    /// written, and [`StorageError::InvalidConfig`] in a build without
    /// columnar support.
    pub fn append_columnar_rows(
        &self,
        table_id: &str,
        rows: &[(Vec<u8>, Vec<u8>)],
    ) -> StorageResult<()> {
        #[cfg(feature = "columnar")]
        {
            let (tree, _, _) = self.open_columnar_table(table_id)?;
            let rows: Vec<crate::columnar::ColumnarRow<'_>> = rows
                .iter()
                .map(|(key, value)| crate::columnar::ColumnarRow { key, value })
                .collect();
            crate::columnar::write_columnar_rows(&tree, &rows)
        }
        #[cfg(not(feature = "columnar"))]
        {
            let _ = rows;
            Err(StorageError::InvalidConfig(format!(
                "the image carries STORAGE COLUMNAR table {table_id}; this build has no \
                 columnar support"
            )))
        }
    }
}

impl Deployment {
    /// The budget background maintenance reads and writes under: every
    /// tree's compactions and the scrub.
    pub fn maintenance_budget(&self) -> &Arc<lsm_tree::rate_limiter::RateLimiter> {
        &self.maintenance
    }

    /// Retune the maintenance budget to `bytes_per_sec` (`0`: unthrottled).
    /// Work already waiting on it is held to the new rate at once.
    pub fn set_maintenance_rate(&self, bytes_per_sec: u64) {
        self.maintenance.set_rate(bytes_per_sec);
    }

    /// Back the maintenance budget off, down to 5% of its rate, while the
    /// smoothed read latency of maintenance stays above `ceiling`; `None`
    /// keeps the budget at its rate.
    pub fn set_maintenance_backoff(&self, ceiling: Option<std::time::Duration>) {
        self.maintenance
            .set_latency_backoff(ceiling.map(lsm_tree::rate_limiter::LatencyBackoff::new));
    }

    /// Hold client writes to `bytes_per_sec` while a partition is past its
    /// slowdown threshold (`0`: full speed until the stop threshold).
    pub fn set_write_slowdown_rate(&self, bytes_per_sec: u64) {
        self.write_slowdown.set_rate(bytes_per_sec);
    }

    /// Resize the block cache every tree shares to `bytes`, for a process
    /// that moves memory between the cache and its other consumers while it
    /// runs. Shrinking evicts down to the new size before it returns, in the
    /// cache's own order, so blocks read often and metadata outlive cold
    /// data; growing loads nothing, the cache fills as reads come.
    pub fn set_block_cache_bytes(&self, bytes: u64) {
        self.opener.cache.set_capacity(bytes);
    }

    /// The block cache's size limit and the bytes it holds now.
    #[must_use]
    pub fn block_cache_bytes(&self) -> (u64, u64) {
        (self.opener.cache.capacity(), self.opener.cache.size())
    }

    /// The most a scan opened now reads ahead in one request, in bytes.
    #[must_use]
    pub fn scan_read_ahead(&self) -> u32 {
        self.opener.tuning.scan_read_ahead()
    }

    /// Have every scan opened from now on read at most `bytes` ahead of
    /// itself in one request (`0`: nothing ahead), in every open tree and in
    /// those opened later. A scan already open keeps the limit it started
    /// with.
    ///
    /// # Errors
    ///
    /// A tree refuses the change; the trees before it keep the new limit.
    pub fn set_scan_read_ahead(&self, bytes: u32) -> StorageResult<()> {
        // A namespace whose trees open meanwhile either is in the engine for
        // the pass below or applies the limit before it publishes.
        let _change = self.begin_scan_change(bytes);
        retune_scan_read_ahead(self.coordinator.sets().system(), bytes)?;
        for set in self.coordinator.sets().namespace_sets() {
            retune_scan_read_ahead(&set, bytes)?;
        }
        Ok(())
    }

    /// Ask the device under each endpoint which I/O scheduler it runs now and
    /// have every tree on it flush the way that scheduler rewards: call it
    /// after a device's scheduler was changed while the store runs. Trees
    /// take the answer at open; until this they keep that one.
    ///
    /// Returns, per endpoint, whether its scheduler idles between queues
    /// (BFQ), which is what the trees' flushes follow.
    pub fn refresh_io_schedulers(&self) -> Vec<(String, bool)> {
        let std_fs = lsm_tree::fs::StdFs;
        let fs: &dyn lsm_tree::fs::Fs = self.opener.config.fs.as_deref().unwrap_or(&std_fs);
        self.endpoints
            .iter()
            .map(|endpoint| {
                (
                    endpoint.id.to_string(),
                    self.opener.tuning.io_policy().refresh(fs, &endpoint.path),
                )
            })
            .collect()
    }

    /// How long a commit of `bytes` waits under slowdown: its turn at the
    /// write rate, after every byte debited before it. Zero without a rate.
    pub(crate) fn write_slowdown_delay(&self, bytes: u64) -> std::time::Duration {
        if self.write_slowdown.rate() == 0 {
            return std::time::Duration::ZERO;
        }
        self.write_slowdown.reserve(bytes)
    }

    /// The timestamp oracle this engine stamps writes with, when opened
    /// via [`StorageEngine::open_with_oracle`]. Subsystems that apply
    /// externally stamped writes (the Raft state machine on followers)
    /// must advance this oracle so local MVCC readers observe them.
    pub fn oracle(&self) -> Option<Arc<coordinode_core::txn::timestamp::TimestampOracle>> {
        self.oracle.clone()
    }

    /// The tree of a partition only the deployment holds
    /// ([`Partition::is_deployment`]).
    ///
    /// # Errors
    ///
    /// [`StorageError::PartitionNotFound`] for a namespace's partition.
    pub fn system_tree(&self, part: Partition) -> StorageResult<&lsm_tree::AnyTree> {
        self.coordinator.system_tree(part)
    }

    /// The tree `id`, when its set is open.
    ///
    /// # Errors
    ///
    /// [`StorageError::PartitionNotFound`] when the tree is not open.
    pub(crate) fn tree_of(&self, id: TreeId) -> StorageResult<lsm_tree::AnyTree> {
        self.coordinator
            .sets()
            .tree(id)
            .ok_or_else(|| StorageError::PartitionNotFound { name: id.name() })
    }

    /// Hold the opening and closing of namespace `namespace`'s set until the
    /// returned guard drops: what a slow open or close of it holds. For
    /// tests of what such a hold leaves free.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn hold_namespace_opening(&self, namespace: NamespaceId) -> impl Drop + '_ {
        self.namespace_turn(namespace)
    }

    /// Hold dropped namespaces' directory removals back while `held`. For
    /// tests of what a drop does before its files go.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn hold_namespace_removals(&self, held: bool) {
        self.reaper.hold_removals(held);
    }

    /// Hold the close of dropped namespaces' trees back while `held`. For
    /// tests of what a drop does before its trees close.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn hold_namespace_closes(&self, held: bool) {
        self.reaper.hold_closes(held);
    }

    /// Whether namespace `namespace`'s set is open in the engine now. For
    /// tests of what an open or close leaves.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn namespace_is_open(&self, namespace: NamespaceId) -> bool {
        self.coordinator.sets().namespace(namespace).is_some()
    }

    /// Namespace `namespace`'s set of trees, opened now when the catalog
    /// holds the namespace live and its set is not open yet.
    ///
    /// # Errors
    ///
    /// [`StorageError::UnknownNamespace`] when the catalog holds no live
    /// namespace of that id; its trees cannot be opened.
    pub(crate) fn namespace_set(&self, namespace: NamespaceId) -> StorageResult<Arc<SetTrees>> {
        if let Some(set) = self.coordinator.sets().namespace(namespace) {
            set.touch();
            return Ok(set);
        }
        // Counted in before the catalog is read: a drop applied from here on
        // leaves the removal to this turn.
        let mut turn = self.namespace_turn(namespace);
        if let Some(set) = self.coordinator.sets().namespace(namespace) {
            set.touch();
            return Ok(set);
        }
        if !namespace_open::live_at(
            self.system_tree(Partition::Deployment)?,
            namespace,
            lsm_tree::SeqNo::MAX,
        )? {
            return Err(StorageError::UnknownNamespace { namespace });
        }
        // Trees closed for being idle are opened again only once nothing of
        // the closed handles touches their directories.
        for tree in turn.take_closing() {
            tree.wait();
        }
        let records = self.system_tree(Partition::Deployment)?;
        let opened = self
            .opener
            .open_namespace(namespace, records)
            .and_then(|(set, repairs)| {
                self.refuse_lossy_reopen(namespace, records, &set, &repairs)?;
                if let (Some(idx), Some(installations)) =
                    (set.get(Partition::Idx), set.installations())
                {
                    installations.settle(idx, self.next_seqno())?;
                }
                Ok(set)
            })
            .and_then(|set| self.publish_opened(namespace, set, &mut turn));
        let set = match opened {
            Ok(set) => set,
            // Dropped meanwhile: the set it opened removes the files.
            Err(e @ StorageError::UnknownNamespace { .. }) => return Err(e),
            Err(e) => {
                // The trees opened before the failure made their files.
                turn.left_files();
                return Err(e);
            }
        };
        // Brought up to the clock the settle moved, the window held all
        // along, as the store's own open does.
        self.coordinator.advance_gc_watermark();
        Ok(set)
    }

    /// Refuse the trees of `namespace`, opened after the store, when their
    /// open lost something: `repairs`, and those of the tables of `set`. The
    /// trees keep the report of it, so the store's next open restores what
    /// they lost or refuses. One never written to had nothing to lose:
    /// `records` tell.
    ///
    /// # Errors
    ///
    /// [`StorageError::RebuildOwed`], or a record cannot be read.
    fn refuse_lossy_reopen(
        &self,
        namespace: NamespaceId,
        records: &lsm_tree::AnyTree,
        set: &SetTrees,
        repairs: &[OpenRepair],
    ) -> StorageResult<()> {
        for repair in repairs {
            tracing::warn!(
                tree = %repair.tree,
                lossy = repair.is_lossy(),
                "a namespace's tree opened after the store was repaired"
            );
        }
        let lossy = repairs.iter().any(OpenRepair::is_lossy);
        #[cfg(feature = "columnar")]
        let lossy = lossy
            || set
                .table_repairs()
                .lock()
                .iter()
                .any(|repair| repair.is_lossy());
        #[cfg(not(feature = "columnar"))]
        let _ = set;
        if !lossy
            || closed_sets::never_used(records, namespace)?
            || coverage::Opening::read(records, namespace)? == Some(coverage::Opening::Never)
        {
            return Ok(());
        }
        Err(StorageError::RebuildOwed {
            path: self.data_dir.display().to_string(),
        })
    }
}

impl StorageEngine {
    /// Get a tree handle by logical partition: the namespace's own, or the
    /// system set's for a partition only the deployment holds.
    ///
    /// The tree holds keys as stored: in the index tree a generation key
    /// sits under this member's installation of the generation, not under
    /// the generation itself. Read and write through the engine's methods,
    /// which translate.
    pub fn tree(&self, part: Partition) -> StorageResult<&lsm_tree::AnyTree> {
        // The deployment's own trees need no namespace: a member's engine
        // reaches them before its namespace arrives.
        if part.is_deployment() {
            return self.coordinator.system_tree(part);
        }
        self.coordinator.tree_in(self.set()?, part)
    }

    /// The index tree's installation catalog, when `part` is the index
    /// partition.
    #[inline]
    pub(crate) fn installations_of(
        &self,
        part: Partition,
    ) -> Option<&crate::engine::installation::Installations> {
        // Asked of any other tree, it opens no namespace to say there is
        // none: a member joining a group replaces its catalog before it
        // serves one, with first openings held off.
        if part != Partition::Idx {
            return None;
        }
        self.set().ok()?.installations()
    }

    /// The namespace's index tree installation catalog.
    #[inline]
    fn installations(&self) -> StorageResult<&crate::engine::installation::Installations> {
        self.set()?
            .installations()
            .ok_or_else(|| StorageError::PartitionNotFound {
                name: Partition::Idx.name().to_string(),
            })
    }

    /// This member's published installation of `generation` in the index
    /// partition: the identity of the local copy reads of the generation
    /// resolve to now. `None` when the generation has no copy here.
    pub fn installation_of(
        &self,
        generation: coordinode_core::index::identity::GenerationId,
    ) -> Option<u64> {
        self.set()
            .ok()?
            .installations()?
            .current()
            .installation(generation.as_raw())
    }

    /// This member's installation of `generation`, bound now when it has
    /// none yet: the copy a guard taken before the generation's first write
    /// protects is the one that write lands in.
    ///
    /// # Errors
    ///
    /// [`StorageError::InstallationCatalog`] when the installation ids are
    /// exhausted; a write failure.
    pub fn bind_installation(
        &self,
        generation: coordinode_core::index::identity::GenerationId,
    ) -> StorageResult<u64> {
        self.installations()?.bind(
            self.tree(Partition::Idx)?,
            generation.as_raw(),
            self.next_seqno(),
        )
    }

    /// Every generation this member holds a published installation of,
    /// whether or not the catalog still names it or names it already.
    /// Empty for an engine bound to no namespace.
    pub fn installed_generations(&self) -> Vec<coordinode_core::index::identity::GenerationId> {
        self.set()
            .ok()
            .and_then(|set| Some(set.installations()?.current()))
            .map_or_else(Vec::new, |bindings| {
                bindings
                    .generations()
                    .map(coordinode_core::index::identity::GenerationId::from_raw)
                    .collect()
            })
    }

    /// The installation being prepared to replace this member's copy of
    /// `generation` ([`Self::stage_generation`]), if one is.
    pub fn staging_installation_of(
        &self,
        generation: coordinode_core::index::identity::GenerationId,
    ) -> Option<u64> {
        self.set()
            .ok()?
            .installations()?
            .current()
            .staging(generation.as_raw())
    }

    /// Begin replacing this member's copy of `generation` in the index
    /// partition: a new installation is registered beside the published one,
    /// and from this call on every write of the generation reaches both. A
    /// history taken after this call ([`Self::export_generation_history`],
    /// here or on a peer) fills it.
    ///
    /// The replacement is filled with [`Self::import_generation_history`],
    /// completed with [`Self::finish_generation_import`] and swapped in with
    /// [`Self::publish_generation`], or dropped with
    /// [`Self::abandon_generation`]. A crash before it is completed drops it
    /// at the next open.
    ///
    /// # Errors
    ///
    /// [`StorageError::InstallationCatalog`] when the generation has no copy
    /// here or already has a replacement in preparation; a write failure.
    pub fn stage_generation(
        &self,
        generation: coordinode_core::index::identity::GenerationId,
    ) -> StorageResult<()> {
        self.admit_replacement_write()?;
        self.installations()?.stage(
            self.tree(Partition::Idx)?,
            self.coverage_domain(),
            generation.as_raw(),
            self.next_seqno(),
        )?;
        Ok(())
    }

    /// A log position every effect below which the index tree `idx` holds,
    /// read while no batch applies. The embedded journal applies proposals
    /// concurrently, so its applied prefix is the bound. A Raft state machine
    /// applies its entries in order, and an entry with no index effects
    /// leaves no marker in the tree, so one past the highest marker is.
    fn applied_position(&self, idx: &lsm_tree::AnyTree) -> StorageResult<u64> {
        match &self.coverage {
            Some(coverage) if self.coverage_domain() == Domain::Journal => {
                Ok(coverage.applied_prefix())
            }
            _ => Ok(TreeCoverage::read(idx, self.coverage_domain())?.next_uncovered()),
        }
    }

    /// The log whose positions this engine's applies are recorded in: the
    /// Raft log when a state machine runs over the engine, the embedded
    /// journal otherwise.
    fn coverage_domain(&self) -> Domain {
        if self.raft_fence().is_some() {
            Domain::Raft
        } else {
            Domain::Journal
        }
    }

    /// Write `entries`, versions of `generation`'s history in logical keys,
    /// into its replacement at their own seqnos. A version the replacement
    /// already holds is written again unchanged. Returns how many were
    /// written.
    ///
    /// The writes are admitted like any other, every [`IMPORT_ADMISSION_STRIDE`]
    /// entries: refused below the free-space reserve or at the endpoint's
    /// hard limit, which the reserve exists to keep for reclaiming space,
    /// not for building copies. A refused import has written a prefix of
    /// `entries`; running it again, or the whole history, is safe, since a
    /// version written twice is unchanged.
    ///
    /// # Errors
    ///
    /// [`StorageError::InstallationCatalog`] when the generation has no
    /// replacement in preparation or an entry lies outside it;
    /// [`StorageError::OutOfSpace`] or [`StorageError::CapacityExhausted`]
    /// when the write is not admitted.
    pub fn import_generation_history(
        &self,
        generation: coordinode_core::index::identity::GenerationId,
        entries: &[crate::engine::installation::HistoryEntry],
    ) -> StorageResult<usize> {
        let written = self.installations()?.import(
            self.tree(Partition::Idx)?,
            generation.as_raw(),
            entries,
            IMPORT_ADMISSION_STRIDE,
            || self.admit_replacement_write(),
        );
        self.coordinator.flush_trigger().wrote_unmeasured();
        written
    }

    /// Admit a write that prepares a replacement copy of an index generation,
    /// as a client write to the index partition is admitted.
    fn admit_replacement_write(&self) -> StorageResult<()> {
        self.space.admit_free_space()?;
        // A stride of entries must fit; once written they are owed by the
        // memtable, so the admission need not outlive the check.
        self.admit_partition_write(
            [Partition::Idx],
            crate::engine::footprint::footprint_of(0, IMPORT_ADMISSION_STRIDE),
        )
        .map(drop)
    }

    /// Record that `generation`'s replacement holds its complete imported
    /// history. The record is written to the tree after the imported
    /// versions, and a flush persists the tree's writes as a prefix, so it
    /// reaches disk no earlier than they do; one lost to a crash leaves the
    /// replacement to be dropped at the next open. `covers_through` and
    /// `history_from` are the imported history's bounds
    /// ([`GenerationHistory`](crate::engine::installation::GenerationHistory)):
    /// a history taken after [`Self::stage_generation`] returned qualifies,
    /// one taken before does not, and once published the copy refuses reads
    /// at snapshots below `history_from`.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::import_generation_history`];
    /// [`StorageError::PositionBehind`] for a history that ends before the
    /// replacement's registration.
    pub fn finish_generation_import(
        &self,
        generation: coordinode_core::index::identity::GenerationId,
        covers_through: u64,
        history_from: lsm_tree::SeqNo,
    ) -> StorageResult<()> {
        self.installations()?.mark_imported(
            self.tree(Partition::Idx)?,
            generation.as_raw(),
            covers_through,
            history_from,
            self.next_seqno(),
        )
    }

    /// Swap `generation`'s completed replacement in for its copy: from this
    /// call on every read of the generation reads the replacement, and the
    /// old copy's entries are deleted. A reader already holding the old copy
    /// at an earlier snapshot still reads it.
    ///
    /// # Errors
    ///
    /// [`StorageError::InstallationCatalog`] when the generation has no
    /// completed replacement; a write or flush failure.
    pub fn publish_generation(
        &self,
        generation: coordinode_core::index::identity::GenerationId,
    ) -> StorageResult<()> {
        let tree = self.tree(Partition::Idx)?;
        self.installations()?.publish(
            tree,
            generation.as_raw(),
            self.next_seqno(),
            self.next_seqno(),
        )?;
        self.write_out(self.tree_id(Partition::Idx), tree)?;
        // Cached values were read from the old copy.
        self.write_taps.replaced(self.tree_id(Partition::Idx));
        if let Some(cache) = &self.tiered_cache {
            cache.clear_partition(self.tree_id(Partition::Idx));
        }
        Ok(())
    }

    /// Drop `generation`'s replacement; the generation keeps its copy.
    ///
    /// # Errors
    ///
    /// [`StorageError::InstallationCatalog`] when the generation has no
    /// replacement in preparation; a write failure.
    pub fn abandon_generation(
        &self,
        generation: coordinode_core::index::identity::GenerationId,
    ) -> StorageResult<()> {
        self.installations()?.abandon(
            self.tree(Partition::Idx)?,
            generation.as_raw(),
            self.next_seqno(),
            self.next_seqno(),
        )
    }

    /// The history this member's copy of `generation` holds, in logical
    /// keys and seqno order: the portable form another member, or a
    /// replacement here, is filled from.
    ///
    /// # Errors
    ///
    /// [`StorageError::InstallationCatalog`] when the generation has no copy
    /// here or holds a version a history entry cannot carry; a read failure.
    pub fn export_generation_history(
        &self,
        generation: coordinode_core::index::identity::GenerationId,
    ) -> StorageResult<crate::engine::installation::GenerationHistory> {
        self.installations()?.export(
            self.tree(Partition::Idx)?,
            |idx| self.applied_position(idx),
            generation.as_raw(),
            self.oldest_readable_seqno(),
        )
    }

    /// Where the logical `key` of `part` is stored, for a read: as written,
    /// or under its generation's installation (written into `buf`). `None`
    /// when its generation has no installation here: nothing is stored
    /// under it.
    #[inline]
    fn stored_key<'a>(
        &self,
        part: Partition,
        key: &'a [u8],
        buf: &'a mut Vec<u8>,
    ) -> Option<&'a [u8]> {
        use crate::engine::installation::Located;
        #[cfg(any(test, feature = "test-faults"))]
        {
            self.catalog_trace.looked_up(part, key);
            self.node_reads.got(part);
        }
        if part != Partition::Idx {
            return Some(key);
        }
        match self.set().ok()?.installations()?.current().locate(key, buf) {
            Located::Raw(key) | Located::Bound(key) => Some(key),
            Located::Unbound => None,
        }
    }

    /// Scan the keys of `part` starting with the logical `prefix` at
    /// `seqno`, giving keys back as addressed.
    fn scan_prefix_at(
        &self,
        part: Partition,
        prefix: &[u8],
        seqno: lsm_tree::SeqNo,
    ) -> StorageResult<StorageIter> {
        let tree = self.tree(part)?;
        let entries = match part {
            Partition::Idx => {
                let bindings = self.installations()?.current();
                bindings.check_prefix_history(prefix, seqno)?;
                crate::engine::installation::scan_prefix(part, tree, &bindings, prefix, seqno)
            }
            _ => coverage::user_prefix(part, tree, prefix, seqno),
        };
        #[cfg(any(test, feature = "test-faults"))]
        let entries = self
            .node_reads
            .scanned(part, self.catalog_trace.scanned(part, prefix, entries));
        Ok(entries)
    }

    /// Scan the logical range `(lo, hi)` of `part` at `seqno`, never into
    /// the reserved namespace, giving keys back as addressed.
    fn scan_range_at(
        &self,
        part: Partition,
        lo: std::ops::Bound<&[u8]>,
        hi: std::ops::Bound<&[u8]>,
        seqno: lsm_tree::SeqNo,
    ) -> StorageResult<StorageIter> {
        use std::ops::Bound;
        let tree = self.tree(part)?;
        let lo = match lo {
            Bound::Included(k) => Bound::Included(coverage::clamp_user_start(k)),
            Bound::Excluded(k) if k < coverage::USER_KEYSPACE_START => {
                Bound::Included(coverage::USER_KEYSPACE_START)
            }
            Bound::Excluded(k) => Bound::Excluded(k),
            Bound::Unbounded => Bound::Included(coverage::USER_KEYSPACE_START),
        };
        let entries = match part {
            Partition::Idx => {
                let bindings = self.installations()?.current();
                bindings.check_history(lo, hi, seqno)?;
                crate::engine::installation::scan(part, tree, &bindings, lo, hi, seqno)
            }
            _ => {
                let owned = |b: Bound<&[u8]>| match b {
                    Bound::Included(k) => Bound::Included(k.to_vec()),
                    Bound::Excluded(k) => Bound::Excluded(k.to_vec()),
                    Bound::Unbounded => Bound::Unbounded,
                };
                Box::new(
                    tree.range((owned(lo), owned(hi)), seqno, None)
                        .map(move |inner| crate::engine::StorageGuard::raw(part, inner)),
                )
            }
        };
        #[cfg(any(test, feature = "test-faults"))]
        let entries = self.node_reads.scanned(part, entries);
        Ok(entries)
    }

    /// Point lookups of the logical `keys` of `part` at `seqno` through one
    /// tree descent, one result per key, each value as stored: its revision
    /// stamp included. Index generation keys are translated into one shared
    /// buffer; a key of a generation with no installation here finds
    /// nothing.
    fn stored_multi_get_stamped(
        &self,
        part: Partition,
        keys: &[&[u8]],
        seqno: lsm_tree::SeqNo,
    ) -> StorageResult<Vec<Option<lsm_tree::UserValue>>> {
        use crate::engine::installation::Located;
        let tree = self.tree(part)?;
        #[cfg(any(test, feature = "test-faults"))]
        self.node_reads.got_batch(part, keys.len());
        if part != Partition::Idx {
            return Ok(tree.multi_get(keys.iter().copied(), seqno)?);
        }
        let bindings = self.installations()?.current();
        let mut stored = Vec::with_capacity(keys.iter().map(|k| k.len()).sum());
        // Per key: where its stored form sits in `stored`, or `None`.
        let mut spans: Vec<Option<(usize, usize)>> = Vec::with_capacity(keys.len());
        let mut buf = Vec::new();
        for key in keys {
            let at = stored.len();
            match bindings.locate(key, &mut buf) {
                Located::Raw(key) | Located::Bound(key) => {
                    stored.extend_from_slice(key);
                    spans.push(Some((at, stored.len())));
                }
                Located::Unbound => spans.push(None),
            }
        }
        let present: Vec<&[u8]> = spans
            .iter()
            .flatten()
            .map(|&(from, to)| &stored[from..to])
            .collect();
        let mut found = tree.multi_get(present, seqno)?.into_iter();
        Ok(spans
            .iter()
            .map(|span| span.and_then(|_| found.next().flatten()))
            .collect())
    }

    /// Addressing for one write to `part`: binds a new generation in the
    /// index tree on its first write; as written in every other tree.
    fn addressing(
        &self,
        part: Partition,
    ) -> StorageResult<crate::engine::installation::Addressing<'_>> {
        Ok(crate::engine::installation::Addressing::new(
            self.installations_of(part),
            self.tree(part)?,
            self.coordinator.seqno_generator().get(),
        ))
    }

    /// The Layer-3 coordinator reading and writing this namespace.
    ///
    /// Its key-addressed methods read keys as stored; an index generation
    /// key is read through the engine's own methods, which translate it.
    #[must_use]
    pub fn scoped_coordinator(&self) -> crate::engine::coordinator::ScopedCoordinator<'_> {
        // A member's engine bound to no namespace yet reaches the
        // deployment's trees only.
        match self.set() {
            Ok(set) => self.coordinator.scoped(set),
            Err(_) => self.coordinator.scoped(self.coordinator.sets().system()),
        }
    }
}

impl Deployment {
    /// Borrow the Layer-3 coordinator. Replicated-writer and the
    /// seqno-consumer registry plug in at this seam — see
    /// [`LocalMultiModalCoordinator`] doc for the wire-in contract.
    ///
    /// Its key-addressed methods read keys as stored; an index generation
    /// key is read through the engine's own methods, which translate it.
    pub fn coordinator(&self) -> &LocalMultiModalCoordinator {
        &self.coordinator
    }

    /// Root data directory for this engine.
    ///
    /// Subsystems that need their own on-disk sub-directories may derive
    /// paths from this for the **single-endpoint** baseline; with
    /// multi-endpoint placement they instead consult [`Self::endpoints`] /
    /// [`Self::select_oplog_endpoint`].
    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    /// Configured endpoints (the storage-stack endpoint layer).
    /// Subsystems consult this to resolve WAL/oplog/SST placement
    /// targets. Returned by reference — endpoints are config-time immutable
    /// after engine open.
    pub fn endpoints(&self) -> &[crate::engine::config::EndpointConfig] {
        &self.endpoints
    }

    /// The directory of the checkpoints a repair of this store starts from:
    /// what is written for one goes there, or no repair finds it.
    pub fn checkpoint_root(&self) -> PathBuf {
        self.checkpoint_root.lock().clone()
    }

    /// Create a consistent on-disk checkpoint of the whole database in
    /// `target` (which must not yet exist). Each partition tree is captured
    /// as it stands, its memtables included, without a flush: its files are
    /// hard-linked into `target/<partition>/` (copied across volumes) and
    /// what its memtables hold is written there. The oplog directory is
    /// copied alongside. The result is a complete, independently-openable
    /// database in one directory, whatever the endpoint layout it came from:
    /// [`Self::open_checkpoint`] opens it. Nothing grows under the store's
    /// own endpoints for a `target` outside them.
    ///
    /// Blocks: call it off the async runtime. On a store a Raft state
    /// machine runs over, the trees are captured with the applies paused;
    /// otherwise at one cut of the commit clock, each commit below it waited
    /// for and each one past it left out, so every commit is in the trees
    /// whole or not at all (a copied journal replays the ones past it).
    ///
    /// The field interner and schema metadata live in the Schema partition
    /// tree, so they are captured by that tree's checkpoint — no separate
    /// handling needed.
    ///
    /// # Errors
    ///
    /// - `target` already exists, or its parent cannot be created
    /// - a tree cannot be captured or rebuilt in `target`
    /// - [`StorageError::CutNotReady`]: a commit below the cut did not land
    ///   in time; the same checkpoint can be taken again
    /// - the oplog directory cannot be copied
    ///
    /// The store's log keeps nothing for it: one a later repair is to start
    /// from is [`Self::create_rebuild_base`]'s.
    pub fn create_checkpoint(&self, target: &Path) -> StorageResult<CheckpointSummary> {
        self.write_checkpoint(target, CheckpointUse::Copy)
    }

    /// Claim `target` and write a checkpoint into it for `purpose`; a failure
    /// removes what was written.
    fn write_checkpoint(
        &self,
        target: &Path,
        purpose: CheckpointUse,
    ) -> StorageResult<CheckpointSummary> {
        claim_checkpoint_dir(target)?;
        let taken = self.take_checkpoint(target, purpose);
        if taken.is_err() {
            self.discard_checkpoint(target);
        }
        taken
    }

    /// Remove the unsealed checkpoint in `target`: it is no checkpoint, and
    /// its links would keep tables a compaction replaced and its journal copy
    /// its bytes. What the removal leaves on disk stays charged.
    fn discard_checkpoint(&self, target: &Path) {
        if let Err(e) = remove_dir_with(&*self.fs, target) {
            tracing::warn!(?target, error = %e, "removing a failed checkpoint");
        }
    }

    /// The steps of [`Self::write_checkpoint`] after `target` is claimed.
    fn take_checkpoint(
        &self,
        target: &Path,
        purpose: CheckpointUse,
    ) -> StorageResult<CheckpointSummary> {
        let mut summary = CheckpointSummary::default();
        // No reclamation removes journal segments while the checkpoint is
        // taken: the floor its rebuild replays from is kept once it exists.
        let _no_reclaim = self.footprint_reclaim.lock();

        // Fold the applied prefix into every tree first, so the checkpoint's
        // bases, and the journal a rebuild from it needs, are as recent as
        // they can be.
        let replay_floor = self.coverage.as_ref().map(|coverage| {
            let mut folded = coverage.lock_folded();
            self.fold_coverage(coverage, &mut folded, coverage::FoldScope::All)
        });

        // The journal is copied before the trees. A segment the purge drops
        // meanwhile held only entries already persisted in the live trees,
        // which the trees' checkpoint below then carries; copied after the
        // trees instead, a purge could drop entries that reached the trees
        // only after their checkpoint, and the copy would hold them nowhere.
        let src_oplog = self
            .select_oplog_endpoint(0)
            .ok()
            .map(|endpoint| endpoint.path.join("oplog"))
            .filter(|dir| dir.exists());
        if let Some(src) = &src_oplog {
            summary.oplog_bytes = capture_journal(src, &target.join("oplog"), &self.footprints)?;
        }

        let captured = self.checkpoint_trees(target, src_oplog.as_deref(), &mut summary)?;
        // And once more after the trees, up to where the journal ended when
        // they were pinned: entries written before reached the trees of the
        // partitions they touch, but not the first copy of the journal.
        // Without them the copy's next entry would follow a gap the other
        // trees do not cover, and the copy would not open again. Entries
        // written after are past the trees and stay out: replayed, they
        // would bring part of an operation that started after the pins.
        if let (Some(src), Some(end)) = (&src_oplog, &captured.journal_end) {
            summary.oplog_bytes +=
                capture_journal_tail(src, &target.join("oplog"), end, &self.footprints)?;
        }
        self.seal_checkpoint(target, replay_floor.unwrap_or(0), captured.deployment)?;
        // The newest base is the one a rebuild starts from: its trees hold
        // every entry below the folded base, and the journal keeps the rest
        // for it. A copy kept elsewhere is none: the base before it still
        // needs what it needed.
        if purpose == CheckpointUse::RebuildBase
            && let Some(floor) = replay_floor
        {
            self.set_journal_keep_from(floor);
        }
        Ok(summary)
    }

    /// The error a checkpoint step `e` ends the checkpoint with, naming the
    /// step. A refusal for room keeps its kind, so a caller can retry it
    /// once room comes back ([`StorageError::is_out_of_room`]): the typed
    /// refusal as it came, a refused file growth as the same storage-full
    /// error with the step added. Where it was refused is only what the
    /// error itself says; no endpoint is inferred from current counters.
    fn checkpoint_failure(e: StorageError, step: impl FnOnce() -> String) -> StorageError {
        match e {
            StorageError::CapacityExhausted { .. } => e,
            StorageError::Engine(lsm_tree::Error::Io(io))
                if io.kind() == lsm_tree::io::ErrorKind::StorageFull =>
            {
                StorageError::Engine(lsm_tree::Error::Io(lsm_tree::io::Error::new(
                    lsm_tree::io::ErrorKind::StorageFull,
                    format!("{}: {io}", step()),
                )))
            }
            other => StorageError::Io(format!("{}: {other}", step())),
        }
    }

    /// Build every partition tree and columnar table in `target` from pinned
    /// versions ([`Self::checkpoint_pinned`]): nothing is flushed, so taking
    /// the checkpoint needs no room under the store's own endpoints.
    fn checkpoint_trees(
        &self,
        target: &Path,
        journal: Option<&Path>,
        summary: &mut CheckpointSummary,
    ) -> StorageResult<CapturedState> {
        self.checkpoint_pinned(target, journal, summary)
            .map_err(|e| match e {
                // Refusals the caller acts on keep their kind.
                StorageError::TreeSetBusy { .. }
                | StorageError::CutNotReady { .. }
                | StorageError::CatalogMismatch { .. } => e,
                other => Self::checkpoint_failure(other, || "checkpoint the trees".into()),
            })
    }

    /// Where the journal under `src` ends now. The store's own journal tells
    /// it under its append lock, held only for that: its sealed segments
    /// whole and the active one up to its last whole entry, that entry's
    /// bytes handed to the operating system; the files are measured after
    /// the lock is given back. A log this store does not append to itself
    /// (a group's) is measured as its files stand. A checkpoint reads the
    /// end with its trees pinned and copies the journal up to it, never past.
    ///
    /// # Errors
    ///
    /// The journal's lock is poisoned or its buffer cannot be flushed, or
    /// its files cannot be measured.
    pub(crate) fn journal_end(&self, src: &Path) -> StorageResult<JournalEnd> {
        let Some(oplog) = &self.oplog else {
            return journal_lengths(src);
        };
        let crate::oplog::manager::LogEnd { sealed, active } = oplog
            .lock()
            .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?
            .end_to_os()?;
        let rel = |path: &Path| {
            path.strip_prefix(src).map(Path::to_path_buf).map_err(|_| {
                StorageError::Io(format!("journal segment {path:?} lies outside {src:?}"))
            })
        };
        let mut end = JournalEnd::default();
        for path in sealed {
            let len = std::fs::metadata(&path)
                .map_err(|e| StorageError::Io(format!("measure {path:?}: {e}")))?
                .len();
            end.0.insert(rel(&path)?, len);
        }
        if let Some((path, len)) = active {
            end.0.insert(rel(&path)?, len);
        }
        Ok(end)
    }

    /// This member's own journal, when the store keeps one.
    pub(crate) fn local_journal(&self) -> Option<&crate::engine::local_journal::LocalJournal> {
        self.local_journal.as_ref()
    }

    /// The file system every tree writes through.
    pub(crate) fn tree_fs(&self) -> &Arc<dyn lsm_tree::fs::Fs> {
        &self.fs
    }

    /// Carry out `read` through the file system the trees read through:
    /// `io_uring` where the build and the kernel have it, so the segments are
    /// read in one submission. The calling thread waits for it; see
    /// [`PlannedRead::read`](crate::oplog::PlannedRead::read).
    ///
    /// # Errors
    ///
    /// As [`PlannedRead::read`](crate::oplog::PlannedRead::read).
    pub fn read_journal(
        &self,
        read: crate::oplog::PlannedRead,
    ) -> StorageResult<Option<Vec<crate::oplog::OplogEntry>>> {
        read.read(self.fs.as_ref())
    }

    /// How the trees sync their files.
    pub(crate) fn tree_sync(&self) -> lsm_tree::fs::SyncMode {
        self.tree_sync
    }

    /// Make the checkpoint in `target` durable, with the journal index a
    /// rebuild from it replays from and the `deployment` its trees belong to,
    /// and name it a store.
    fn seal_checkpoint(
        &self,
        target: &Path,
        replay_floor: u64,
        deployment: Option<coordinode_core::group::DeploymentId>,
    ) -> StorageResult<()> {
        use std::io::Write as _;
        // Read back without opening the checkpoint, which would change it.
        let path = target.join(REPLAY_FLOOR_FILE);
        let io = |e: std::io::Error| StorageError::Io(format!("write {path:?}: {e}"));
        // no-std: StoragePort trait, caller-injected
        // The floor counts this store's journal: it names the deployment the
        // store's history belongs to, so another store's is not taken for it.
        let mut payload = replay_floor.to_be_bytes().to_vec();
        payload.extend_from_slice(&deployment_tag(deployment));
        let record = seal_record(REPLAY_FLOOR_MAGIC, &payload)?;
        crate::engine::promise::charge_record(&self.footprints, &path, record.len() as u64)?;
        let mut file = std::fs::File::create(&path).map_err(io)?;
        file.write_all(&record).map_err(io)?;
        file.sync_all().map_err(io)?;
        // A checkpoint is a base the Raft log is kept for: durable, both the
        // flushed trees under the endpoints and the copy, before its marker
        // names it a store.
        self.sync_endpoint_devices()?;
        if self.tree_sync == lsm_tree::fs::SyncMode::Barrier {
            self.fs.sync_device(target).map_err(|e| {
                StorageError::Io(format!("flush the device caches under {target:?}: {e}"))
            })?;
        }
        // The copy is a directory of this engine's format, opened as one. It
        // is a copy of this open store, whose layout its own open read.
        crate::format::write_marker(
            target,
            coordinode_core::version::engine_format_version(),
            crate::format::MarkerLayout::TimelineAndImplications,
            &self.footprints,
        )
    }

    /// Open a checkpoint written by [`Self::create_checkpoint`] as a plain
    /// engine over its one directory. The store's own per-level routing
    /// names the endpoints it was written under, so it is replaced by the
    /// single-directory default (see [`StorageConfig::relocated()`]) under
    /// the endpoint id a single-directory server uses, `default`: once
    /// opened here, the checkpoint also opens as that server's data
    /// directory.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::open`].
    pub fn open_checkpoint(checkpoint_dir: &Path) -> StorageResult<Arc<Self>> {
        Self::open_read_base(&Self::read_base_config(checkpoint_dir))
    }

    /// The configuration of a store in `dir` that is read, never maintained:
    /// no compaction rewrites it, and it serves every snapshot it physically
    /// holds.
    pub(crate) fn read_base_config(dir: &Path) -> StorageConfig {
        let mut config = StorageConfig::single_directory(dir);
        config.compaction_workers = 0;
        config.retention_window_secs = u64::MAX;
        config.read_base = true;
        config
    }

    /// Open a store by its [`Self::read_base_config`]. Its seqnos are the
    /// clock that wrote them, so it opens on a clock, as every open of a
    /// directory must.
    pub(crate) fn open_read_base(config: &StorageConfig) -> StorageResult<Arc<Self>> {
        let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
        Self::open_with_oracle(config, oracle)
    }
}

impl StorageEngine {
    /// [`Deployment::open_checkpoint`] as a store of one namespace: bound to
    /// the checkpoint's one namespace, and reaching only the deployment's own
    /// trees when it holds none or several. Opening creates nothing.
    ///
    /// # Errors
    ///
    /// As [`Deployment::open_checkpoint`].
    pub fn open_checkpoint(checkpoint_dir: &Path) -> StorageResult<Self> {
        Ok(Deployment::open_checkpoint(checkpoint_dir)?.member_engine())
    }

    /// The checkpoint at `checkpoint_dir` opened read-only and bound to this
    /// engine's namespace: `None` when the checkpoint holds no such namespace.
    /// Another namespace's trees may hold the same keys and table names, so a
    /// rebuild only ever reads its own namespace's copy.
    ///
    /// # Errors
    ///
    /// The checkpoint cannot be opened, or its catalog cannot be read.
    fn checkpoint_view(&self, checkpoint_dir: &Path) -> StorageResult<Option<StorageEngine>> {
        let checkpoint = Deployment::open_checkpoint(checkpoint_dir)?;
        // A member's engine bound to no namespace rebuilds the deployment's
        // trees only, which the checkpoint's own member engine reaches.
        let Ok(bound) = self.bound() else {
            return Ok(Some(checkpoint.member_engine()));
        };
        match checkpoint.engine(bound.namespace) {
            Ok(view) => Ok(Some(view)),
            Err(StorageError::UnknownNamespace { .. }) => Ok(None),
            Err(err) => Err(err),
        }
    }

    /// Rebuild a corrupt partition from a checkpoint plus oplog replay
    /// (WAL-replay-repair, repair path 2). Used when no healthy replica can
    /// serve the partition — the single-node / embedded / RF=1 case.
    ///
    /// Opens `checkpoint_dir` read-only, physically drops the live (corrupt)
    /// partition tables, reinstalls every version, merge operand and deletion
    /// the checkpoint's copy holds, each at its original seqno, then replays
    /// the entries of `oplog_since` that copy lacks, each at its own commit
    /// timestamp, to roll the partition forward to its current state.
    ///
    /// The rebuild is refused, changing nothing, unless it can prove the
    /// partition's state: the engine keeps a journal, and every applied
    /// journal entry is in the checkpoint's copy or in `oplog_since`.
    ///
    /// The deployment's records take no command while they are rebuilt: one
    /// issued meanwhile (a namespace created or dropped, a grant, a client
    /// operation's outcome) waits, and one acknowledged after `oplog_since`
    /// was read is replayed from the journal too. They are read all the
    /// while, so they are replaced in one step, by their newest versions: a
    /// read at a snapshot from before the rebuild is refused afterwards.
    ///
    /// Same-disk checkpoints only protect against localized corruption;
    /// whole-device loss requires an off-device backup (PITR).
    ///
    /// # Errors
    ///
    /// The checkpoint cannot be opened or read, the journal suffix does not
    /// decode, or the partition cannot be cleared or written.
    pub fn repair_partition_from_checkpoint(
        &self,
        checkpoint_dir: &Path,
        oplog_since: &[OplogEntry],
        partition: Partition,
    ) -> StorageResult<Rebuild> {
        let Some(coverage) = self.coverage.as_ref().filter(|_| self.oplog.is_some()) else {
            return Ok(Rebuild::Refused(RebuildRefusal::NoJournal));
        };
        if rebuild::written_past_journal(partition) {
            return Ok(Rebuild::Refused(RebuildRefusal::NotJournalled));
        }
        if partition == Partition::Deployment {
            return self.rebuild_records(coverage, checkpoint_dir, oplog_since);
        }

        // 1. Prove the state before touching the live partition, against the
        //    checkpoint's copy of this namespace's tree.
        let Some(ckpt) = self.checkpoint_view(checkpoint_dir)? else {
            return Ok(Rebuild::Refused(RebuildRefusal::MissingFromCheckpoint));
        };
        if ckpt
            .open_repairs()
            .iter()
            .any(|r| r.tree == ckpt.tree_id(partition) && r.is_lossy())
        {
            return Ok(Rebuild::Refused(RebuildRefusal::CheckpointDamaged));
        }
        let source = ckpt.tree(partition)?.clone();
        // Before the live tree is touched: what survived in it may be all
        // there is, once the copy turns out not to read.
        if self.copy_is_damaged(self.tree_id(partition), &source) {
            return Ok(Rebuild::Refused(RebuildRefusal::CheckpointDamaged));
        }
        let held = TreeCoverage::read(&source, Domain::Journal)?;
        let alone = self.rebuild_alone()?;
        // Read once: the coverage written in step 4 is exactly what was proved.
        let (next, above) = coverage.applied_snapshot();
        if let Some(refusal) = rebuild::uncovered_entry(&held, oplog_since, (next, &above)) {
            return Ok(Rebuild::Refused(refusal));
        }
        let source_floor = source.retention_floor();
        // The copy's entries are stored under its own installations.
        let source_bindings = ckpt.installations_of(partition).map(|i| i.current());

        // The clear below removes this node's own records with the rest of
        // the tree, so they are read first and put back after the base.
        let Some(local) = self.kept_of_damaged(coverage, partition)? else {
            return Ok(Rebuild::Refused(RebuildRefusal::LocalStateLost));
        };

        // 2. Physically clear the live (corrupt) tables, reinstall the base.
        //    `clear_partition` deletes the table files without reading their
        //    blocks; a range tombstone here would leave them to a compaction
        //    that re-reads the corrupt block we are repairing and aborts with a
        //    ChecksumMismatch. The clear can reach the disk before the rebuilt
        //    data does, so the intent goes first, with the records kept.
        let repair = self.begin_rebuild_keeping(self.tree_id(partition), &local, alone)?;
        self.clear_partition_tree(partition, self.tree(partition)?)?;
        let mut versions = 0;
        for event in rebuild::tree_history(&source)? {
            if self.reinstall_event(partition, source_bindings.as_deref(), event)? {
                versions += 1;
            }
        }
        drop(source);
        drop(ckpt);
        // Not admitted, as nothing the rebuild writes is: the clear gave their
        // room back.
        for (key, value) in &local {
            self.put_admitted(partition, key, value)?;
        }

        // 3. Replay the journal entries the copy lacks for this partition at
        //    their own commit timestamps, each with its coverage marker,
        //    rolling it forward to the current state. What the copy holds is
        //    its own record, not a journal position: a commit landing while
        //    the checkpoint was taken can be in it or not.
        let tree = self.tree(partition)?;
        let replayed = self.replay_into_rebuilt(partition, &held, oplog_since)?;
        self.coordinator.flush_trigger().wrote_unmeasured();
        self.rebind_coverage(partition, next, &above)?;
        // 4. With the history written out and the intent still in place, serve
        //    it.
        self.flush_memtables_in_order(tree)?;
        self.restore_retention_floor(tree, partition, source_floor)?;
        self.finish_rebuild(repair)?;
        // The rebuilt tree is on disk: whatever an open-time repair of it
        // lost is restored.
        self.acknowledge_open_repair(self.tree_id(partition))?;
        Ok(Rebuild::Rebuilt {
            versions,
            replayed,
            extent: RebuildExtent::Whole,
        })
    }

    /// This node's own records in the damaged tree of `partition`, for the
    /// rebuilt one, or `None` when the tree cannot give them. A checkpoint's
    /// copy of them is no proof of what they are now: a route or a member
    /// record changed since. The consensus state (vote, log) is not taken
    /// back from an older copy either: an older vote would let this node vote
    /// twice in one term, so one that cannot be read is given as none. A
    /// rebuild cut short kept the records in its intent, which is read in
    /// place of the tree.
    fn kept_of_damaged(
        &self,
        coverage: &Coverage,
        partition: Partition,
    ) -> StorageResult<Option<Rows>> {
        let kept = match read_kept_rows(&self.data_dir, self.tree_id(partition)).transpose() {
            Some(kept) => {
                kept.and_then(|kept| self.with_closed_sets_now(coverage, partition, kept))
            }
            None => self.node_local_rows(partition),
        };
        match kept {
            Ok(kept) => Ok(Some(kept)),
            Err(e) if partition == Partition::Raft => {
                tracing::warn!(
                    partition = partition.name(),
                    error = %e,
                    "this node's consensus records could not be read from the damaged tree"
                );
                Ok(Some(Rows::new()))
            }
            Err(e) => {
                tracing::error!(
                    partition = partition.name(),
                    error = %e,
                    "this node's own records could not be read from the damaged tree"
                );
                Ok(None)
            }
        }
    }

    /// Whether `copy`, a checkpoint's copy of tree `id`, holds a damaged
    /// block, which the log then names.
    fn copy_is_damaged(&self, id: TreeId, copy: &lsm_tree::AnyTree) -> bool {
        let damage = crate::scrub::damage_in(&self.maintenance, id, copy);
        if let Some(damage) = &damage {
            tracing::error!(tree = %id, %damage, "the checkpoint's copy of a tree is damaged");
        }
        damage.is_some()
    }

    /// Write what each of `entries` that `held` lacks did to `partition` into
    /// its tree, cleared by a rebuild, at the entry's own commit timestamp
    /// and with its marker. Returns how many of them wrote to it.
    fn replay_into_rebuilt<'j>(
        &self,
        partition: Partition,
        held: &TreeCoverage,
        entries: impl IntoIterator<Item = &'j OplogEntry>,
    ) -> StorageResult<usize> {
        let tree = self.tree(partition)?;
        let installations = self.installations_of(partition);
        let mut replayed = 0;
        for entry in entries {
            if held.contains(entry.index, 0) {
                continue;
            }
            // A rebuilt index partition derives its DERIVED entries from the
            // journal entry's own data ops, which it does not replay itself.
            let ops = crate::oplog::convert::resolve_entry_ops(&entry.ops)?;
            let ops = ops_of_tree(&ops, self.namespace(), partition);
            if ops.is_empty() {
                continue;
            }
            apply_oplog_ops_at(
                partition,
                tree,
                installations,
                &ops,
                entry.ts,
                entry.index,
                Domain::Journal,
            )?;
            // The whole history may be many memtables long.
            self.coordinator.flush_trigger().wrote_unmeasured();
            replayed += 1;
        }
        Ok(replayed)
    }

    /// Rebuild `partition` of this namespace from the journal alone, without
    /// a checkpoint: its tree is cleared and every entry since the namespace
    /// was created is replayed into it, each at its own commit timestamp.
    ///
    /// Refused, changing nothing, unless `journal` holds the whole history of
    /// the tree: the entry that created the namespace and every entry applied
    /// since, those included that only other trees still tell of. What the
    /// damaged tree says it holds proves nothing.
    ///
    /// Precondition, as for [`Self::repair_partition_from_checkpoint`]: no
    /// write to the partition is in flight.
    ///
    /// # Errors
    ///
    /// An entry does not decode, or the partition cannot be cleared or
    /// written.
    pub fn repair_partition_from_journal(
        &self,
        journal: &RetainedJournal,
        partition: Partition,
    ) -> StorageResult<Rebuild> {
        let Some(coverage) = self.coverage.as_ref().filter(|_| self.oplog.is_some()) else {
            return Ok(Rebuild::Refused(RebuildRefusal::NoJournal));
        };
        if !rebuild::journalled_whole(partition) {
            return Ok(Rebuild::Refused(RebuildRefusal::NotJournalled));
        }
        let alone = self.rebuild_alone()?;
        let (next, above) = coverage.applied_snapshot();
        let history = match self.whole_history(journal, (next, &above)) {
            Ok(history) => history,
            Err(refusal) => return Ok(Rebuild::Refused(refusal)),
        };

        let id = self.tree_id(partition);
        let mut repair = self.enter_repair(id)?;
        repair._alone = Some(alone);
        write_rebuild_intent(&self.data_dir, RebuildTarget::Tree(id))?;
        let tree = self.tree(partition)?;
        self.clear_partition_tree(partition, tree)?;
        let replayed = self.replay_into_rebuilt(partition, &TreeCoverage::default(), history)?;
        self.rebind_coverage(partition, next, &above)?;
        self.flush_memtables_in_order(tree)?;
        // Nothing was written before the history begins.
        self.restore_retention_floor(tree, partition, 0)?;
        self.finish_rebuild(repair)?;
        self.acknowledge_open_repair(id)?;
        Ok(Rebuild::Rebuilt {
            versions: 0,
            replayed,
            extent: RebuildExtent::Whole,
        })
    }

    /// Every entry applied since this namespace was created, as `journal`
    /// holds them, with `applied` the applied set.
    fn whole_history<'j>(
        &self,
        journal: &'j RetainedJournal,
        applied: (u64, &[u64]),
    ) -> Result<&'j [OplogEntry], RebuildRefusal> {
        let bound = self.bound().map_err(|_| RebuildRefusal::BeginningLost)?;
        journal.whole_history(bound.namespace, applied)
    }

    /// Every entry journalled past `read`, the journal from the replay floor
    /// of the checkpoint at `checkpoint_dir` as it was read earlier.
    fn journal_past(
        &self,
        checkpoint_dir: &Path,
        read: &[OplogEntry],
    ) -> StorageResult<Vec<OplogEntry>> {
        let from = match read.last() {
            // An index the journal gave: below the end of its range.
            Some(last) => last.index + 1,
            None => self.checkpoint_replay_floor(checkpoint_dir)?,
        };
        Ok(self.oplog_read_since(from)?.unwrap_or_default())
    }

    /// Lower the retention floor of `tree`, rebuilt as `partition`'s and
    /// raised by the rebuild's clear, to what its reinstalled history serves:
    /// the checkpoint copy's own floor `source_floor`, or just below the GC
    /// watermark the rebuilt tree has been flushed under, whichever is
    /// higher, since a flush may have collected history below that
    /// watermark. A floor already at or below it is left alone.
    ///
    /// Precondition: the reinstalled history is written out, and the
    /// rebuild's intent stays in place until the tree's devices are synced
    /// after this call: a crash before that leaves the rebuild owed, whichever
    /// floor the tree comes back with.
    fn restore_retention_floor(
        &self,
        tree: &lsm_tree::AnyTree,
        partition: Partition,
        source_floor: lsm_tree::SeqNo,
    ) -> StorageResult<()> {
        // A snapshot at or above the watermark W reads intact history: the
        // collection below W keeps each key's newest version below it. The
        // clamp is the rule itself: a watermark of 0 collected nothing, so
        // nothing is refused.
        let collected = self
            .coordinator
            .gc_watermark_value_for(partition)
            .saturating_sub(1);
        let floor = source_floor.max(collected);
        if floor < tree.retention_floor() {
            tree.lower_retention_floor(floor)?;
        }
        Ok(())
    }

    /// Write one event of a checkpoint copy's history into the rebuilt
    /// `partition` at its original seqno, translated from the copy's
    /// installations (`source_bindings`, for the index partition) to this
    /// engine's. Returns whether the event belongs to the rebuilt tree: the
    /// reserved keys do not (the coverage record is written once the rebuild
    /// is proved, and the index catalog stays this member's), nor do this
    /// node's own records (taken from the live tree) or entries under a
    /// retired installation.
    fn reinstall_event(
        &self,
        partition: Partition,
        source_bindings: Option<&crate::engine::installation::Bindings>,
        event: lsm_tree::ScanSinceEvent,
    ) -> StorageResult<bool> {
        use lsm_tree::ScanSinceEvent;

        let tree = self.tree(partition)?;
        let mut addressing = crate::engine::installation::Addressing::new(
            self.installations_of(partition),
            tree,
            event.seqno(),
        );
        let written = match event {
            ScanSinceEvent::RangeTombstone {
                start_key,
                end_key,
                seqno,
            } => {
                let start = coverage::clamp_user_start(&start_key);
                // The consensus partition holds only this node's own records.
                if start >= end_key.as_ref() || partition == Partition::Raft {
                    return Ok(false);
                }
                let logical = match source_bindings {
                    Some(bindings) => bindings.logical_ranges_until(start, end_key.to_vec()),
                    None => vec![(start.to_vec(), end_key.to_vec())],
                };
                let mut added = 0;
                for (start, end) in logical {
                    let stored = addressing.range(&start, &end);
                    let staging = addressing.staging_range(&start, &end);
                    for (start, end) in stored.into_iter().chain(staging) {
                        if start < end {
                            added += tree.remove_range(start, end, seqno);
                        }
                    }
                }
                Some((added, tree.active_memtable().size()))
            }
            ScanSinceEvent::Insert { key, value, seqno } => {
                self.reinstall_point(partition, source_bindings, &mut addressing, &key, |key| {
                    Ok(tree.insert(key, value.clone(), seqno))
                })?
            }
            ScanSinceEvent::InsertCells { key, cells, seqno } => {
                self.reinstall_point(partition, source_bindings, &mut addressing, &key, |key| {
                    rebuild::insert_cells(tree, &key, &cells, seqno)
                })?
            }
            ScanSinceEvent::MergeOperand {
                key,
                operand,
                seqno,
            } => {
                self.reinstall_point(partition, source_bindings, &mut addressing, &key, |key| {
                    Ok(tree.merge(key, operand.clone(), seqno))
                })?
            }
            ScanSinceEvent::PointTombstone { key, seqno } => {
                self.reinstall_point(partition, source_bindings, &mut addressing, &key, |key| {
                    Ok(tree.remove(key, seqno))
                })?
            }
            ScanSinceEvent::WeakTombstone { key, seqno } => {
                self.reinstall_point(partition, source_bindings, &mut addressing, &key, |key| {
                    Ok(tree.remove_weak(key, seqno))
                })?
            }
        };
        let Some((added, memtable)) = written else {
            return Ok(false);
        };
        self.coordinator
            .flush_trigger()
            .wrote(tree, partition, added, memtable);
        Ok(true)
    }

    /// The point write of [`Self::reinstall_event`]: `write` applied to the
    /// stored key of the copy's physical `key` and to its replacement's, or
    /// `None` when the key does not belong to the rebuilt tree.
    fn reinstall_point(
        &self,
        partition: Partition,
        source_bindings: Option<&crate::engine::installation::Bindings>,
        addressing: &mut crate::engine::installation::Addressing<'_>,
        key: &[u8],
        write: impl Fn(Vec<u8>) -> StorageResult<(u64, u64)>,
    ) -> StorageResult<Option<(u64, u64)>> {
        if coverage::is_reserved(key) {
            return Ok(None);
        }
        let logical = match source_bindings {
            Some(bindings) => match bindings.logical_key(key) {
                Some(logical) => logical,
                None => return Ok(None),
            },
            None => key.to_vec(),
        };
        if raft_coverage::is_node_local(partition, &logical) {
            return Ok(None);
        }
        let stored = addressing.point(&logical)?.to_vec();
        let staging = addressing.staging_point(&logical).map(<[u8]>::to_vec);
        let (mut added, mut memtable) = write(stored)?;
        if let Some(staging) = staging {
            let (more, size) = write(staging)?;
            added += more;
            memtable = size;
        }
        Ok(Some((added, memtable)))
    }

    /// Rebuild `STORAGE COLUMNAR` table `table_id` from a checkpoint plus the
    /// journal, as [`Self::repair_partition_from_checkpoint`] rebuilds a
    /// partition: after an open-time salvage lost part of its tree, or a
    /// rebuild cut short. The table's tree is replaced by every version,
    /// merge operand and deletion the checkpoint's copy holds, each at its
    /// original seqno, the entries of `oplog_since` that copy lacks are
    /// replayed into it at their own timestamps, and its coverage record is
    /// bound to the journal.
    ///
    /// A table the checkpoint holds no tree of is rebuilt from `oplog_since`
    /// alone when it was declared after the checkpoint.
    ///
    /// The rebuild installs only a state it can prove, and refuses otherwise,
    /// changing nothing: the checkpoint must hold the table, or show by its
    /// catalog that the table came later, every applied journal entry must be
    /// in the checkpoint's copy or in `oplog_since`, and
    /// no entry of `oplog_since` past the checkpoint may write one of
    /// `catalog_keys` (the schema partition keys of the table's catalog
    /// entry), since a DROP and a re-create under the same name would make the
    /// checkpoint's table a different one.
    ///
    /// History the checkpoint's copy no longer holds (versions a compaction
    /// collected before it was taken) stays collected.
    ///
    /// Precondition, as for a partition: no write to the table is in flight.
    ///
    /// # Errors
    ///
    /// The checkpoint cannot be opened or read, the journal suffix does not
    /// decode, or the table's tree cannot be replaced or written.
    #[cfg(feature = "columnar")]
    pub fn repair_table_from_checkpoint(
        &self,
        checkpoint_dir: &Path,
        oplog_since: &[OplogEntry],
        table_id: &str,
        catalog_keys: &[Vec<u8>],
    ) -> StorageResult<Rebuild> {
        let Some(coverage) = self.coverage.as_ref().filter(|_| self.oplog.is_some()) else {
            return Ok(Rebuild::Refused(RebuildRefusal::NoJournal));
        };

        // 1. Prove the state before touching the live table. A catalog change
        //    the checkpoint does not hold may be a DROP and a re-create: the
        //    checkpoint's table and the live one are then different tables
        //    under one name.
        // The checkpoint's copy of this namespace's table: the same name may
        // be a table of another namespace too.
        let Some(ckpt) = self.checkpoint_view(checkpoint_dir)? else {
            return Ok(Rebuild::Refused(RebuildRefusal::MissingFromCheckpoint));
        };
        let Some(source) = ckpt.columnar_table_tree(table_id) else {
            return self.repair_table_declared_since(&ckpt, oplog_since, table_id, coverage);
        };
        if ckpt.lossy_table_repairs().iter().any(|t| t == table_id)
            || self.copy_is_damaged(self.tree_id(Partition::Node), &source)
        {
            return Ok(Rebuild::Refused(RebuildRefusal::CheckpointDamaged));
        }
        let held = TreeCoverage::read(&source, Domain::Journal)?;
        let catalog_held = TreeCoverage::read(ckpt.tree(Partition::Schema)?, Domain::Journal)?;
        // Read once: the coverage written in step 4 is exactly what was proved.
        let (next, above) = coverage.applied_snapshot();
        let changed =
            rebuild::catalog_change(self.namespace(), &catalog_held, oplog_since, catalog_keys)?;
        if let Some(refusal) =
            changed.or_else(|| rebuild::uncovered_entry(&held, oplog_since, (next, &above)))
        {
            return Ok(Rebuild::Refused(refusal));
        }
        // The checkpoint stays open, and so in place, until its copy is read.
        let rebuilt = self.rebuild_table(table_id, Some(source), &held, oplog_since, (next, above));
        drop(ckpt);
        rebuilt
    }

    /// Rebuild table `table_id`, of which the checkpoint `ckpt` views holds no
    /// tree, from the entries of `oplog_since` alone, where the checkpoint's
    /// catalog proves that they hold its whole history
    /// ([`rebuild::rows_before_the_journal`]). Refused otherwise, changing
    /// nothing.
    #[cfg(feature = "columnar")]
    fn repair_table_declared_since(
        &self,
        ckpt: &StorageEngine,
        oplog_since: &[OplogEntry],
        table_id: &str,
        coverage: &Coverage,
    ) -> StorageResult<Rebuild> {
        let catalog = ckpt.tree(Partition::Schema)?;
        let id = ckpt.tree_id(Partition::Schema);
        let lossy = |r: &OpenRepair| r.tree == id && r.is_lossy();
        if ckpt.open_repairs().iter().any(lossy) || self.copy_is_damaged(id, catalog) {
            return Ok(Rebuild::Refused(RebuildRefusal::CheckpointDamaged));
        }
        // A tree that names no declaration may hold rows of this one, written
        // by a release that journalled them ahead of it.
        let name = crate::columnar::table_of_tree(table_id);
        if name != table_id && self.columnar_table_tree(name).is_some() {
            return Ok(Rebuild::Refused(RebuildRefusal::TableUndeclared));
        }
        let (next, above) = coverage.applied_snapshot();
        if let Some(refusal) =
            rebuild::rows_before_the_journal(catalog, oplog_since, (next, &above), table_id)?
        {
            return Ok(Rebuild::Refused(refusal));
        }
        match rebuild::table_history(oplog_since, self.namespace(), table_id)? {
            Err(refusal) => Ok(Rebuild::Refused(refusal)),
            Ok(rows) => {
                let held = TreeCoverage::default();
                self.rebuild_table(table_id, None, &held, rows, (next, above))
            }
        }
    }

    /// Rebuild `STORAGE COLUMNAR` table `table_id` from the journal alone, as
    /// [`Self::repair_partition_from_journal`] rebuilds a partition: from the
    /// entry that declared the table in force under its name.
    ///
    /// Refused, changing nothing, unless `journal` holds everything since the
    /// namespace was created and shows the tree to be that table's.
    ///
    /// Precondition, as for a partition: no write to the table is in flight.
    ///
    /// # Errors
    ///
    /// An entry does not decode, or the table's tree cannot be replaced or
    /// written.
    #[cfg(feature = "columnar")]
    pub fn repair_table_from_journal(
        &self,
        journal: &RetainedJournal,
        table_id: &str,
    ) -> StorageResult<Rebuild> {
        let Some(coverage) = self.coverage.as_ref().filter(|_| self.oplog.is_some()) else {
            return Ok(Rebuild::Refused(RebuildRefusal::NoJournal));
        };
        let (next, above) = coverage.applied_snapshot();
        let history = match self.whole_history(journal, (next, &above)) {
            Ok(history) => history,
            Err(refusal) => return Ok(Rebuild::Refused(refusal)),
        };
        match rebuild::table_history(history, self.namespace(), table_id)? {
            Err(refusal) => Ok(Rebuild::Refused(refusal)),
            Ok(rows) => {
                let held = TreeCoverage::default();
                self.rebuild_table(table_id, None, &held, rows, (next, above))
            }
        }
    }

    /// The trees this namespace's tables lost that the open left undecided,
    /// its catalog being owed a repair: for a repair to rebuild once it made
    /// the catalog whole, which is when to ask. Whether anything can give one
    /// back is its rebuild's to say. A repair cut short before that leaves
    /// them to the next open, which finds them by the repaired catalog.
    ///
    /// # Errors
    ///
    /// The catalog cannot be read; asked again, the answer is the same.
    pub fn lost_tables(&self) -> StorageResult<Vec<String>> {
        #[cfg(feature = "columnar")]
        {
            let own = self.namespace();
            let mut suspects = self.suspect_tables.lock();
            let mut lost = Vec::new();
            for (_, name) in suspects.iter().filter(|(of, _)| *of == own) {
                let declared = crate::engine::table_trees::declared_table(self, name)?;
                if let crate::columnar::Declared::Table(label) = declared {
                    let tree = crate::columnar::tree_id(name, label);
                    if self.columnar_table_tree(&tree).is_none() {
                        lost.push(tree);
                    }
                }
            }
            suspects.retain(|(of, _)| *of != own);
            Ok(lost)
        }
        #[cfg(not(feature = "columnar"))]
        Ok(Vec::new())
    }

    /// The first table this namespace's catalog declares and has no tree of,
    /// by name and the id of the tree: an image may bring a declaration
    /// without the table. Walks the declarations up to it, one at a time.
    ///
    /// # Errors
    ///
    /// The catalog cannot be read.
    pub fn first_table_without_tree(&self) -> StorageResult<Option<(String, String)>> {
        #[cfg(feature = "columnar")]
        {
            let schema = self.tree(Partition::Schema)?;
            let missing = crate::engine::table_trees::first_table_without_tree(schema, |tree| {
                self.columnar_table_tree(&tree).is_some()
            })?;
            Ok(missing.map(|(name, label)| {
                let tree = crate::columnar::tree_id(&name, label);
                (name, tree)
            }))
        }
        #[cfg(not(feature = "columnar"))]
        Ok(None)
    }

    /// Whether tree `table_id` is one a drop or a replacement of its table
    /// left behind: no table the catalog declares reads it. What it lost is
    /// owed to nobody, and the intent to rebuild it goes.
    ///
    /// # Errors
    ///
    /// The catalog cannot be read, or the intent cannot be removed.
    #[cfg(feature = "columnar")]
    pub fn forget_left_table(&self, table_id: &str) -> StorageResult<bool> {
        let registry = self.columnar()?;
        let left =
            registry.left_over(|name| crate::engine::table_trees::declared_table(self, name))?;
        if !left.iter().any(|(id, _)| id == table_id) {
            return Ok(false);
        }
        self.set()?
            .table_repairs()
            .lock()
            .retain(|repair| repair.table != table_id);
        let target = RebuildTarget::Table(self.namespace(), table_id);
        remove_rebuild_intent(&self.data_dir, target, &self.footprints)?;
        Ok(true)
    }

    /// Install a proven rebuild of table `table_id`: the history of `source`,
    /// a checkpoint's copy of it that holds the entries of `held`, if there is
    /// one, then its rows in `oplog_since` that `held` lacks. `(next, above)`
    /// is the applied set both were proved to hold.
    #[cfg(feature = "columnar")]
    fn rebuild_table(
        &self,
        table_id: &str,
        source: Option<lsm_tree::AnyTree>,
        held: &TreeCoverage,
        oplog_since: &[OplogEntry],
        (next, above): (u64, Vec<u64>),
    ) -> StorageResult<Rebuild> {
        // Without a copy nothing was written before the entries begin.
        let source_floor = source.as_ref().map_or(0, |tree| tree.retention_floor());

        // 2. Replace the live tree with the checkpoint's copy, version by
        //    version. The drop is on disk at once while the rebuilt tree is
        //    not, so the intent goes first. The new tree is cleared before
        //    the history goes in: its floor then refuses every older snapshot
        //    until the whole history is back.
        let target = RebuildTarget::Table(self.namespace(), table_id);
        // Held alone until the rebuilt table is installed (the end of this
        // call): no capture pins it dropped or half filled.
        let _alone = self.rebuild_alone()?;
        // The rebuilt tree stands for the same table: it keeps the stamp the
        // table was created with (none for one the store held at its open), so
        // a transaction that read the table before a later creation under its
        // name is still refused a row in it.
        let registry = self.columnar()?;
        let created_at = registry
            .get_stamped(table_id)
            .map_or(0, |(_, _, created_at)| created_at);
        write_rebuild_intent(&self.data_dir, target)?;
        registry.drop_table(table_id)?;
        let tree = registry.create_or_open_with(table_id, created_at, |_| Ok(()))?;
        tree.clear()?;
        #[cfg(any(test, feature = "test-faults"))]
        if let Some(hook) = self.on_rebuild_cleared.lock().as_mut() {
            hook();
        }
        let mut versions = 0;
        if let Some(source) = source {
            for event in rebuild::tree_history(&source)? {
                let (added, memtable) = rebuild::replay_event(&tree, event)?;
                self.coordinator
                    .flush_trigger()
                    .wrote(&tree, Partition::Node, added, memtable);
                versions += 1;
            }
        }

        // 3. Replay the table's rows the copy lacks, each at its entry's ts
        //    with its marker, rolling the table forward to the journal's end.
        let mut replayed = 0;
        let own = self.namespace().as_raw();
        for entry in oplog_since {
            if held.contains(entry.index, 0) {
                continue;
            }
            // A row belongs to the namespace whose marker precedes it.
            let mut namespace = None;
            for op in crate::oplog::convert::resolve_entry_ops(&entry.ops)?.iter() {
                if let OplogOp::Namespace { id } = op {
                    namespace = Some(*id);
                    continue;
                }
                if let OplogOp::ColumnarInsert {
                    table_id: table,
                    key,
                    value,
                    ..
                } = op
                    && namespace == Some(own)
                    && table == table_id
                {
                    let (added, memtable) = apply_columnar_rows(
                        &tree,
                        [(key.as_slice(), value.as_slice())],
                        entry.ts,
                        Some(coverage::Mark::of_journal(entry.index)),
                    )?;
                    self.coordinator
                        .flush_trigger()
                        .wrote(&tree, Partition::Node, added, memtable);
                    replayed += 1;
                }
            }
        }

        // 4. The tree holds every entry proved in step 1: record it, after
        //    the rebuilt rows, then persist the tree, serve its history and
        //    drop the intent. A table keeps the versions the node partition
        //    keeps, under its watermark.
        let domain = Domain::Journal;
        let at = self.next_seqno();
        tree.insert(domain.base_key(), coverage::encode_base(next, &[]), at);
        for index in above {
            tree.insert(domain.marker_key(index, 0).as_slice(), &[][..], at);
        }
        self.flush_memtables_in_order(&tree)?;
        self.restore_retention_floor(&tree, Partition::Node, source_floor)?;
        self.sync_tree_devices(&tree)?;
        // A table keeps its rows as the node partition's tree does.
        self.verify_rebuilt(self.tree_id(Partition::Node), &tree, || {
            format!("the {table_id} columnar table of {}", self.namespace())
        })?;
        remove_rebuild_intent(&self.data_dir, target, &self.footprints)?;
        // What an open-time salvage of the table lost is restored.
        self.acknowledge_table_repair(table_id)?;
        Ok(Rebuild::Rebuilt {
            versions,
            replayed,
            extent: RebuildExtent::Whole,
        })
    }

    /// This node's own records in `partition` (see
    /// [`raft_coverage::is_node_local`]), read from the live tree as stored,
    /// revisions included: what [`Self::put_stored`] writes back.
    fn node_local_rows(&self, partition: Partition) -> StorageResult<Rows> {
        let prefixes: &[&[u8]] = match partition {
            Partition::Raft => &[b""],
            _ => raft_coverage::node_local_prefixes(partition),
        };
        let mut rows = Rows::new();
        for prefix in prefixes {
            for guard in self.prefix_scan(partition, prefix)? {
                let (key, value) = guard.into_stored()?;
                rows.push((key.to_vec(), value.to_vec()));
            }
        }
        // No scan yields a reserved key; what the closed namespaces held is
        // this node's own as well.
        if partition == Partition::Deployment {
            rows.extend(closed_sets::rows(self.tree(partition)?)?);
        }
        Ok(rows)
    }

    /// `kept`, the records the intent of a `partition` rebuild cut short
    /// holds, with what is recorded of closed namespaces as it is now. A
    /// close since then wrote its record to the tree, which stands. One the
    /// tree lacks went with the clear and is taken from the intent, unless it
    /// speaks for trees a purge has found open since: they carry the purge's
    /// bound, and the record would speak of an earlier close. The caller
    /// holds the fold lock.
    fn with_closed_sets_now(
        &self,
        coverage: &Coverage,
        partition: Partition,
        kept: Rows,
    ) -> StorageResult<Rows> {
        if partition != Partition::Deployment {
            return Ok(kept);
        }
        let now = closed_sets::rows(self.tree(partition)?)?;
        let below = coverage.purged_below();
        let mut rows = Rows::with_capacity(kept.len() + now.len());
        for (key, value) in kept {
            if let Some(namespace) = closed_sets::namespace_of(&key) {
                let purged_open = || {
                    Scope::Namespace(namespace)
                        .partitions()
                        .all(|part| coverage.based(TreeId::namespace(namespace, part)) >= below)
                };
                if now.iter().any(|(current, _)| *current == key)
                    || (closed_sets::HeldSet::decode(&value)?.speaks_for_trees() && purged_open())
                {
                    continue;
                }
            }
            rows.push((key, value));
        }
        rows.extend(now);
        Ok(rows)
    }

    /// After a rebuild replayed the journal into `partition` up to its end,
    /// record in the partition's tree that it holds the applied set it proved
    /// it holds: every index below `next`, and `above`. The clear removed its
    /// old record.
    fn rebind_coverage(&self, partition: Partition, next: u64, above: &[u64]) -> StorageResult<()> {
        let tree = self.tree(partition)?;
        // Written after the rebuilt data, so a persisted record implies the
        // data it covers is persisted.
        let at = self.next_seqno();
        let domain = Domain::Journal;
        let payload = self
            .coverage
            .as_ref()
            .map(|coverage| coverage.journal_payload(self.tree_id(partition)))
            .unwrap_or_default();
        tree.insert(domain.base_key(), coverage::encode_base(next, &payload), at);
        for &index in above {
            tree.insert(domain.marker_key(index, 0).as_slice(), &[][..], at);
        }
        self.coordinator.flush_trigger().wrote_unmeasured();
        Ok(())
    }
}

impl Deployment {
    /// The partitions whose rebuild started and did not finish: a crash
    /// between clearing a tree and persisting its rebuilt data. Such a tree
    /// holds an unknown part of its data and of its coverage record, so only
    /// a new full rebuild restores it.
    ///
    /// # Errors
    ///
    /// The intent directory cannot be read.
    pub fn pending_rebuilds(&self) -> StorageResult<Vec<TreeId>> {
        Ok(read_rebuild_intents(&self.data_dir)?.trees)
    }

    /// Record, durably, that tree `id` is known to be damaged, until a
    /// rebuild of it is done: an open reads no tree in full, so it would
    /// serve this one as whole. It finds the record as it does that of a
    /// rebuild cut short ([`Self::pending_rebuilds`]), which one that stands
    /// already stays. A repair of some ranges of the tree running now, or
    /// begun later, does not discharge it: only one of the whole tree does.
    /// So it is told of every damage found, a record that stands already
    /// included: that one may be of such a repair, and go with it.
    ///
    /// # Errors
    ///
    /// The record cannot be written. One that stands is not removed for less
    /// than the whole tree even so.
    pub fn owe_rebuild(&self, id: TreeId) -> StorageResult<()> {
        let mut found = self.found_damaged.lock();
        found.insert(id);
        write_rebuild_intent(&self.data_dir, RebuildTarget::Tree(id))
    }

    /// Remove the rebuild intents of `trees`, each rebuilt whole: whatever
    /// was found damaged in them is gone.
    fn discharge_whole(&self, trees: &[TreeId]) -> StorageResult<()> {
        let mut found = self.found_damaged.lock();
        self.remove_tree_intents(trees)?;
        for id in trees {
            found.remove(id);
        }
        Ok(())
    }

    /// Remove the rebuild intents that repairs of `trees` wrote for
    /// themselves. The intent of a tree found damaged stays: the repair did
    /// not look for that damage.
    fn withdraw_own_intents(&self, trees: &[TreeId]) -> StorageResult<()> {
        let found = self.found_damaged.lock();
        let own: Vec<TreeId> = trees
            .iter()
            .copied()
            .filter(|id| !found.contains(id))
            .collect();
        self.remove_tree_intents(&own)
    }

    /// Whether the open verified every block of `partition`'s tree, before
    /// it read it, at the version the tree still has: a verification now
    /// would read the same blocks for the same answer. Only the deployment's
    /// records are verified that early, where the open goes on to verify the
    /// trees a checkpoint backs.
    #[must_use]
    pub fn verified_at_open(&self, partition: Partition) -> bool {
        use lsm_tree::AbstractTree as _;
        partition == Partition::Deployment
            && self.deployment_verified.is_some_and(|version| {
                self.system_tree(partition)
                    .is_ok_and(|tree| tree.current_version().id() == version)
            })
    }

    /// The `STORAGE COLUMNAR` tables whose rebuild started and did not
    /// finish, with their namespace: like a tree's, only a new rebuild
    /// restores them.
    ///
    /// # Errors
    ///
    /// The intent directory cannot be read.
    pub fn pending_table_rebuilds(&self) -> StorageResult<Vec<(NamespaceId, String)>> {
        Ok(read_rebuild_intents(&self.data_dir)?.tables)
    }

    /// Whether a tree or a table of this store is owed a rebuild: one that
    /// did not finish, or what an open salvaged with a loss. What its record
    /// says of the entries it holds proves nothing until then.
    ///
    /// # Errors
    ///
    /// The intent directory cannot be read.
    pub fn owes_a_rebuild(&self) -> StorageResult<bool> {
        let pending = read_rebuild_intents(&self.data_dir)?;
        let trees = self.owed_open_repairs();
        for id in trees.iter().map(|repair| repair.tree).chain(pending.trees) {
            if self.serves_tree(id)? {
                return Ok(true);
            }
        }
        for (namespace, _) in self.lossy_tables().into_iter().chain(pending.tables) {
            if self.serves_tree(TreeId::namespace(namespace, Partition::Schema))? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Record, durably, that some ranges of tree `id` are about to be
    /// rebuilt, by a caller that is `alone`: a crash part way leaves them in a
    /// state only a whole rebuild answers for. Removed by
    /// [`StorageEngine::finish_range_rebuild`] once they are on disk.
    ///
    /// `None`, changing nothing, for a tree owed a whole rebuild already: what
    /// it lost is not told by any ranges. Looked at here, under the repair and
    /// with the set of trees held, and not when the ranges were chosen: a
    /// repair that failed since then left its intent. One recorded after this
    /// by [`Self::owe_rebuild`] outlives the repair.
    fn begin_range_rebuild<'e>(
        &'e self,
        id: TreeId,
        alone: crate::engine::tree_set::TreeSetExclusive<'e>,
    ) -> StorageResult<Option<PartitionRepair<'e>>> {
        // Published before the intent lands and before any tree is touched:
        // an observation from here on sees the repair, whatever step it is at.
        let mut active = self.enter_repair(id)?;
        active._alone = Some(alone);
        match self.pending_rebuilds() {
            Ok(owed) if !owed.contains(&id) => {
                write_rebuild_intent(&self.data_dir, RebuildTarget::Tree(id))?;
                Ok(Some(active))
            }
            other => {
                self.leave_repair(id);
                other.map(|_| None)
            }
        }
    }

    /// The set of trees alone, for a rebuild from a checkpoint: from its
    /// first destructive step until its result is installed no capture pins
    /// its tree. Its intent keeps a capture away after a failure too.
    ///
    /// # Errors
    ///
    /// [`StorageError::TreeSetBusy`] when operations hold the set for longer
    /// than [`REBUILD_TREE_SET_WAIT`].
    fn rebuild_alone(&self) -> StorageResult<crate::engine::tree_set::TreeSetExclusive<'_>> {
        self.tree_set
            .exclusive(REBUILD_TREE_SET_WAIT)
            .ok_or(StorageError::TreeSetBusy {
                operation: "repair",
                waited_ms: REBUILD_TREE_SET_WAIT_MS,
            })
    }

    /// Record, durably, that tree `id` is about to be rebuilt whole, by a
    /// caller that is `alone`. The rebuild puts `kept`, the tree's own records
    /// read before its clear, back after it: the intent holds them, so an
    /// open after a crash in between still has them. Removed by
    /// [`StorageEngine::finish_rebuild`] once the rebuilt tree is on disk.
    fn begin_rebuild_keeping<'e>(
        &'e self,
        id: TreeId,
        kept: &Rows,
        alone: crate::engine::tree_set::TreeSetExclusive<'e>,
    ) -> StorageResult<PartitionRepair<'e>> {
        let mut active = self.enter_repair(id)?;
        active._alone = Some(alone);
        self.record_kept(id, kept)?;
        Ok(active)
    }

    /// Write the rebuild intent of tree `id`, under a repair taken, with the
    /// records of its own `kept` that the rebuild puts back after its clear.
    /// Only the Schema trees have such records outside the consensus
    /// partition, which no copy rebuilds.
    fn record_kept(&self, id: TreeId, kept: &Rows) -> StorageResult<()> {
        if id.part == Partition::Deployment {
            self.disown_closure_ledger();
        }
        write_rebuild_intent_with(
            &self.data_dir,
            RebuildTarget::Tree(id),
            replacement::encode_intent(id.part, kept)?,
            &self.footprints,
        )
    }

    /// The deployment tree is about to lose its content: from here on the
    /// ledger in memory is not the tree's, and a stored record read for it
    /// answers nothing.
    fn disown_closure_ledger(&self) {
        let mut state = self.closure.lock();
        state.installation += 1;
        self.ledger_owed
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Take the repair of tree `id` and mark it under repair until
    /// [`Self::leave_repair`].
    ///
    /// # Errors
    ///
    /// Another repair of the tree is running.
    pub(crate) fn enter_repair(&self, id: TreeId) -> StorageResult<PartitionRepair<'_>> {
        let mut marks = self.repairs.lock();
        if !marks.running.insert(id) {
            return Err(StorageError::InvalidConfig(format!(
                "a repair of the {id} tree is already running"
            )));
        }
        marks.under.insert(id);
        *marks.begun.entry(id).or_default() += 1;
        Ok(PartitionRepair {
            engine: self,
            tree: id,
            _alone: None,
        })
    }

    /// Whether tree `id` is under repair: it may be cleared or hold a copy
    /// only partly installed.
    pub(crate) fn is_under_repair(&self, id: TreeId) -> bool {
        self.repairs.lock().under.contains(&id)
    }

    /// How many repairs of tree `id` began since the open: what was known of
    /// its content before one of them may not hold after it. A repair that
    /// has the set of trees alone does not begin while the set is held.
    pub fn repairs_begun(&self, id: TreeId) -> u64 {
        self.repairs.lock().begun.get(&id).copied().unwrap_or(0)
    }

    /// Whether a tree of `scope` is under repair, and how many repairs of its
    /// trees have begun since the store opened: every replacement of a tree's
    /// content is made under one.
    ///
    /// # Errors
    ///
    /// `scope` names no namespace.
    fn scope_repairs(
        &self,
        scope: &crate::engine::fixed_cut::CutScope,
    ) -> StorageResult<(bool, u64)> {
        let trees = scope.trees()?;
        let marks = self.repairs.lock();
        Ok(trees.fold((false, 0), |(under, begun), id| {
            (
                under || marks.under.contains(&id),
                begun + marks.begun.get(&id).copied().unwrap_or(0),
            )
        }))
    }

    /// The repairs of `scope`'s trees begun before a cut of it is taken. One
    /// running now could end before the cut's first page, which would then
    /// read the installed copy with nothing to tell it by: no cut is taken
    /// beside it. One beginning later is counted past these.
    ///
    /// # Errors
    ///
    /// [`StorageError::CutNotReady`] while a tree of `scope` is under repair;
    /// `scope` names no namespace.
    fn repairs_before_cut(&self, scope: &crate::engine::fixed_cut::CutScope) -> StorageResult<u64> {
        let (under, begun) = self.scope_repairs(scope)?;
        if under {
            return Err(StorageError::CutNotReady {
                reason: format!(
                    "a tree the {} rows are read from is under repair",
                    scope.partition().name()
                ),
            });
        }
        Ok(begun)
    }

    /// A tree under repair, if any is.
    pub(crate) fn any_under_repair(&self) -> Option<TreeId> {
        self.repairs.lock().under.iter().next().copied()
    }

    /// End the repair of tree `id`.
    fn leave_repair(&self, id: TreeId) {
        self.repairs.lock().under.remove(&id);
    }

    /// Refuse a repair taken on another store.
    pub(crate) fn check_repair(&self, repair: &PartitionRepair<'_>) -> StorageResult<()> {
        if core::ptr::eq(repair.engine, self) {
            Ok(())
        } else {
            Err(StorageError::InvalidConfig(format!(
                "the repair of the {} tree was taken on another store",
                repair.tree
            )))
        }
    }
}

impl StorageEngine {
    /// Sync the tree `repair` rebuilt, read it back, then drop its intent and
    /// end the repair. Only the repair's holder can finish it.
    ///
    /// A tree that does not read back whole stays owed its rebuild, the
    /// intent and what it was rebuilt from in place.
    ///
    /// Precondition: the tree's memtables are written out
    /// ([`Self::flush_memtables_in_order`]).
    ///
    /// # Errors
    ///
    /// [`StorageError::RebuildDamaged`] when the rebuilt tree holds a damaged
    /// block. `repair` was taken on another store; the sync or the intent
    /// removal failed, leaving the partition owed a repair.
    fn finish_rebuild(&self, repair: PartitionRepair<'_>) -> StorageResult<()> {
        self.check_repair(&repair)?;
        let id = repair.tree;
        let tree = self.tree_of(id)?;
        self.sync_tree_devices(&tree)?;
        self.verify_rebuilt(id, &tree, || format!("the {id} tree"))?;
        self.discharge_rebuild(repair, || Ok(()))
    }

    /// [`Self::finish_rebuild`] of a repair that rebuilt part of its tree,
    /// which held the files `held` before: those written since are read back,
    /// and no other, so the check costs what the repair wrote. The tree stays
    /// owed a rebuild when it was found damaged meanwhile.
    ///
    /// # Errors
    ///
    /// As [`Self::finish_rebuild`].
    fn finish_range_rebuild(
        &self,
        repair: PartitionRepair<'_>,
        held: &crate::scrub::HeldFiles,
    ) -> StorageResult<()> {
        self.check_repair(&repair)?;
        let id = repair.tree;
        let tree = self.tree_of(id)?;
        self.sync_tree_devices(&tree)?;
        self.read_back(
            || held.damage_since(&self.maintenance, &tree),
            || format!("the {id} tree"),
        )?;
        self.establish_rebuilt(id.part, || Ok(()))?;
        self.withdraw_own_intents(&[id])?;
        self.end_rebuild(id);
        drop(repair);
        Ok(())
    }

    /// Read back what a rebuild, of the tree or table `name` names, has put on
    /// disk in `tree`, before anything says the rebuild is done. `id` is the
    /// partition's tree, or for a table one that keeps its rows as tables do.
    fn verify_rebuilt(
        &self,
        id: TreeId,
        tree: &lsm_tree::AnyTree,
        name: impl FnOnce() -> String,
    ) -> StorageResult<()> {
        self.read_back(
            || crate::scrub::damage_in(&self.maintenance, id, tree),
            name,
        )
    }

    /// Refuse the result of a rebuild, of the tree or table `name` names, in
    /// which `damage` finds some.
    fn read_back(
        &self,
        damage: impl FnOnce() -> Option<String>,
        name: impl FnOnce() -> String,
    ) -> StorageResult<()> {
        #[cfg(any(test, feature = "test-faults"))]
        if let Some(hook) = self.on_rebuilt.lock().as_mut() {
            hook();
        }
        match damage() {
            None => Ok(()),
            Some(damage) => Err(StorageError::RebuildDamaged {
                path: self.data_dir.display().to_string(),
                tree: name(),
                damage,
            }),
        }
    }

    /// Persist the tree `repair` replaced from a copy, run `last` (the
    /// repair's own finishing effects, such as qualifying a transferred
    /// index) while the repair still holds the partition, then drop the
    /// intent and end the repair: nothing else repairs the partition, and it
    /// is not ready, until `last` is done.
    ///
    /// # Errors
    ///
    /// `repair` was taken on another store, which is refused before anything
    /// changes here; a flush, `last` or the intent removal failed, leaving
    /// the partition owed a repair.
    fn finish_rebuild_with(
        &self,
        repair: PartitionRepair<'_>,
        last: impl FnOnce() -> StorageResult<()>,
    ) -> StorageResult<()> {
        self.check_repair(&repair)?;
        self.flush_memtables(&self.tree_of(repair.tree)?)?;
        self.discharge_rebuild(repair, last)
    }

    /// End `repair`, whose tree is rebuilt whole and persisted: what it
    /// establishes, `last` among it, then its intent.
    fn discharge_rebuild(
        &self,
        repair: PartitionRepair<'_>,
        last: impl FnOnce() -> StorageResult<()>,
    ) -> StorageResult<()> {
        let id = repair.tree;
        self.establish_rebuilt(id.part, last)?;
        self.discharge_whole(&[id])?;
        self.end_rebuild(id);
        drop(repair);
        Ok(())
    }

    /// What a rebuilt tree of `partition`, on disk already, establishes while
    /// its repair still holds it, `last` among it.
    fn establish_rebuilt(
        &self,
        partition: Partition,
        last: impl FnOnce() -> StorageResult<()>,
    ) -> StorageResult<()> {
        if partition == Partition::Schema {
            // The dictionary was rebuilt: views read before it reread it.
            self.note_field_dictionary_change();
        }
        last()?;
        if partition == Partition::Deployment {
            // The rebuilt tree's ledger, whichever way it was rebuilt, is the
            // one answered from here on.
            self.install_stored_closure_ledger()?;
        }
        Ok(())
    }

    /// The rebuild of tree `id` is over, its intent gone.
    fn end_rebuild(&self, id: TreeId) {
        if id.part == Partition::Deployment {
            self.ledger_owed
                .store(false, std::sync::atomic::Ordering::Release);
        }
        self.leave_repair(id);
    }

    /// What a partition replaced from a copy establishes before its repair
    /// ends ([`Self::finish_rebuild_with`]'s last step): the index tree's
    /// transferred copies qualified against `index_inventory`, in records that
    /// may take `room`. (The Schema tree's closure ledger is installed by the
    /// finish of any of its rebuilds.) A failure leaves the partition owed its
    /// repair.
    pub(crate) fn establish_replaced(
        &self,
        partition: Partition,
        index_inventory: Option<&[u8]>,
        room: &RecordRoom,
    ) -> StorageResult<()> {
        if partition == Partition::Idx {
            self.index_transfer_installed_taking(index_inventory, room)
        } else {
            Ok(())
        }
    }

    /// Apply one journal op of the commit at `revision` again, at the next
    /// seqno: what it writes keeps the revision it was committed with. Ops
    /// that target no partition (Noop, Raft bookkeeping, columnar rows) are
    /// no-ops here; the callers filter them out by partition before calling.
    fn apply_repair_op(
        &self,
        partition: Partition,
        op: &OplogOp,
        revision: u64,
    ) -> StorageResult<()> {
        match op {
            OplogOp::Insert { key, value, .. } => {
                let stored = crate::engine::revision::stored(partition, key, value, revision)?;
                self.put_stored(partition, key, &stored)
            }
            OplogOp::Delete { key, .. } => self.delete(partition, key),
            OplogOp::Merge { key, operand, .. } => {
                self.merge_committed_at(partition, key, operand, Some(revision))
            }
            OplogOp::RemoveRange { start, end, .. } => self.remove_range(partition, start, end),
            OplogOp::Noop
            | OplogOp::RaftEntry { .. }
            | OplogOp::RaftTruncation { .. }
            | OplogOp::ColumnarInsert { .. }
            | OplogOp::Namespace { .. } => Ok(()),
            OplogOp::Derive { .. } | OplogOp::Unit { .. } => Err(unresolved_unit()),
        }
    }

    /// [`Self::apply_repair_op`] for what `op` does inside `ranges`, each
    /// `[start, end)`: a write of a key in none of them is left out, a range
    /// delete is clipped to each.
    fn apply_repair_op_within(
        &self,
        partition: Partition,
        op: &OplogOp,
        revision: u64,
        ranges: &[(Vec<u8>, Vec<u8>)],
    ) -> StorageResult<()> {
        match op {
            OplogOp::Insert { key, .. }
            | OplogOp::Delete { key, .. }
            | OplogOp::Merge { key, .. } => {
                if ranges.iter().any(|(start, end)| key >= start && key < end) {
                    self.apply_repair_op(partition, op, revision)?;
                }
                Ok(())
            }
            OplogOp::RemoveRange { start, end, .. } => {
                for (lost_start, lost_end) in ranges {
                    let s = start.max(lost_start);
                    let e = end.min(lost_end);
                    if s < e {
                        self.remove_range(partition, s, e)?;
                    }
                }
                Ok(())
            }
            OplogOp::Noop
            | OplogOp::RaftEntry { .. }
            | OplogOp::RaftTruncation { .. }
            | OplogOp::ColumnarInsert { .. }
            | OplogOp::Namespace { .. } => Ok(()),
            OplogOp::Derive { .. } | OplogOp::Unit { .. } => Err(unresolved_unit()),
        }
    }

    /// Range-scoped WAL-replay-repair: rebuild ONLY the inclusive `[min, max]`
    /// key ranges of `partition` from a checkpoint plus oplog replay, leaving
    /// every SST outside those ranges untouched. Used after a lossy open-time
    /// salvage whose losses are key-scopable
    /// ([`OpenRepair::scoped_ranges`]); the cost is proportional to the lost
    /// data plus the post-checkpoint oplog window, not the partition size.
    ///
    /// Exactly-once per range: each range is cleared with a range tombstone
    /// (safe here — salvage already rewrote the tree checksum-clean, so no
    /// corrupt block can be re-read), the checkpoint base rows inside it are
    /// reinstalled, and the post-checkpoint ops whose keys fall inside it are
    /// replayed in order. A replayed `RemoveRange` op is CLIPPED to its
    /// intersection with the lost ranges: outside them the live tree already
    /// holds the op's final effect, and re-applying the delete at a fresh
    /// seqno would erase writes that originally landed after it.
    ///
    /// The restored rows are written above the clearing range tombstone, so
    /// at fresh seqnos, each with the revision it was committed with. The
    /// deployment's records, which are read all the while, are not cleared:
    /// only the rows of the ranges found wrong are written, and a range that
    /// can hold a record of the store's own is refused. Refused, changing
    /// nothing, as a full rebuild is when the checkpoint and the journal
    /// cannot prove the partition's state.
    ///
    /// # Errors
    ///
    /// The checkpoint cannot be opened or read, the journal suffix does not
    /// decode, or the partition cannot be written.
    pub fn repair_partition_ranges_from_checkpoint(
        &self,
        checkpoint_dir: &Path,
        oplog_since: &[OplogEntry],
        partition: Partition,
        ranges: &[KeyRange],
    ) -> StorageResult<Rebuild> {
        use std::ops::Bound;

        let Some(coverage) = self.coverage.as_ref().filter(|_| self.oplog.is_some()) else {
            return Ok(Rebuild::Refused(RebuildRefusal::NoJournal));
        };
        if rebuild::written_past_journal(partition) {
            return Ok(Rebuild::Refused(RebuildRefusal::NotJournalled));
        }
        if partition == Partition::Deployment {
            return self.restore_record_ranges(coverage, checkpoint_dir, oplog_since, ranges);
        }
        let ranges = self.addressed_ranges(partition, ranges)?;
        // 1. Open the checkpoint read-only and export the base rows inside
        //    each lost range, with the record of which journal entries the
        //    base holds. The checkpoint engine is dropped before the live
        //    engine is mutated.
        let (base, held): (Rows, TreeCoverage) = {
            let Some(ckpt) = self.checkpoint_view(checkpoint_dir)? else {
                return Ok(Rebuild::Refused(RebuildRefusal::MissingFromCheckpoint));
            };
            if ckpt
                .open_repairs()
                .iter()
                .any(|r| r.tree == ckpt.tree_id(partition) && r.is_lossy())
            {
                return Ok(Rebuild::Refused(RebuildRefusal::CheckpointDamaged));
            }
            let mut rows = Vec::new();
            for (start, end) in &ranges {
                for guard in ckpt.scan_range_at(
                    partition,
                    Bound::Included(start),
                    Bound::Excluded(end),
                    ckpt.snapshot(),
                )? {
                    // As stored: the row keeps the revision it carries.
                    match guard.into_stored() {
                        Ok((k, v)) => rows.push((k.to_vec(), v.to_vec())),
                        // Its bytes are damaged: another source may be whole.
                        Err(err) if rebuild::names_damage(&err) => {
                            tracing::error!(
                                tree = %ckpt.tree_id(partition),
                                %err,
                                "the checkpoint's copy of a lost range is damaged"
                            );
                            return Ok(Rebuild::Refused(RebuildRefusal::CheckpointDamaged));
                        }
                        Err(err) => return Err(err.into()),
                    }
                }
            }
            match TreeCoverage::read(ckpt.tree(partition)?, Domain::Journal) {
                Ok(held) => (rows, held),
                // What the copy holds cannot be told: as damaged as its rows.
                Err(StorageError::Engine(err)) if rebuild::names_damage(&err) => {
                    tracing::error!(
                        tree = %ckpt.tree_id(partition),
                        %err,
                        "the checkpoint's record of what it covers is damaged"
                    );
                    return Ok(Rebuild::Refused(RebuildRefusal::CheckpointDamaged));
                }
                Err(err) => return Err(err),
            }
        };
        let (next, above) = coverage.applied_snapshot();
        if let Some(refusal) = rebuild::uncovered_entry(&held, oplog_since, (next, &above)) {
            return Ok(Rebuild::Refused(refusal));
        }
        match self.rebuild_ranges(partition, &ranges, &base, &held, oplog_since)? {
            Some(rebuilt) => Ok(rebuilt),
            None => self.repair_partition_from_checkpoint(checkpoint_dir, oplog_since, partition),
        }
    }

    /// [`Self::repair_partition_ranges_from_checkpoint`] without a checkpoint:
    /// the lost `ranges` are rebuilt from the journal alone, which must hold
    /// everything since the namespace was created. The rest of the tree is
    /// neither read nor written.
    ///
    /// # Errors
    ///
    /// An entry does not decode, or the partition cannot be written.
    pub fn repair_partition_ranges_from_journal(
        &self,
        journal: &RetainedJournal,
        partition: Partition,
        ranges: &[KeyRange],
    ) -> StorageResult<Rebuild> {
        let Some(coverage) = self.coverage.as_ref().filter(|_| self.oplog.is_some()) else {
            return Ok(Rebuild::Refused(RebuildRefusal::NoJournal));
        };
        if !rebuild::journalled_whole(partition) {
            return Ok(Rebuild::Refused(RebuildRefusal::NotJournalled));
        }
        let ranges = self.addressed_ranges(partition, ranges)?;
        let (next, above) = coverage.applied_snapshot();
        let history = match self.whole_history(journal, (next, &above)) {
            Ok(history) => history,
            Err(refusal) => return Ok(Rebuild::Refused(refusal)),
        };
        match self.rebuild_ranges(partition, &ranges, &[], &TreeCoverage::default(), history)? {
            Some(rebuilt) => Ok(rebuilt),
            None => self.repair_partition_from_journal(journal, partition),
        }
    }

    /// The inclusive `ranges` of `partition`'s tree as stored, in the keys the
    /// application addresses, each `[start, end)`. In the index tree a stored
    /// range is one logical range per installation it crosses.
    fn addressed_ranges(
        &self,
        partition: Partition,
        ranges: &[KeyRange],
    ) -> StorageResult<Vec<(Vec<u8>, Vec<u8>)>> {
        if partition == Partition::Idx {
            let bindings = self.installations()?.current();
            return Ok(ranges
                .iter()
                .flat_map(|(min, max)| bindings.logical_ranges(min, max))
                .collect());
        }
        Ok(ranges
            .iter()
            .map(|(min, max)| {
                let mut end = max.to_vec();
                end.push(0);
                (min.to_vec(), end)
            })
            .collect())
    }

    /// Put `base`, rows as stored, and what `entries` do past `held`, the
    /// record of what `base` holds, in place of the contents of `ranges`, each
    /// `[start, end)`. Every record keeps the revision it was committed with,
    /// whatever seqno it lands at. `None`, changing nothing, when the tree is
    /// owed a whole rebuild by now.
    fn rebuild_ranges(
        &self,
        partition: Partition,
        ranges: &[(Vec<u8>, Vec<u8>)],
        base: &[(Vec<u8>, Vec<u8>)],
        held: &TreeCoverage,
        entries: &[OplogEntry],
    ) -> StorageResult<Option<Rebuild>> {
        #[cfg(test)]
        if let Some(hook) = self.on_ranges_read.lock().take() {
            hook();
        }
        // A crash part way leaves the ranges' state unknown while the coverage
        // record still claims the entries, so the intent turns the next open's
        // repair into a full rebuild.
        let id = self.tree_id(partition);
        let Some(repair) = self.begin_range_rebuild(id, self.rebuild_alone()?)? else {
            return Ok(None);
        };
        let tree = self.tree(partition)?;
        let files = crate::scrub::HeldFiles::of(tree);
        for (start, end) in ranges {
            self.remove_range(partition, start, end)?;
        }
        for (key, stored) in base {
            self.put_stored(partition, key, stored)?;
        }

        // The ops the base lacks that intersect the lost ranges, in journal
        // order, DERIVED work derived from the whole entry first.
        let mut replayed = 0;
        for entry in entries {
            if held.contains(entry.index, 0) {
                continue;
            }
            replayed += 1;
            let ops = crate::oplog::convert::resolve_entry_ops(&entry.ops)?;
            for op in ops_of_tree(&ops, self.namespace(), partition) {
                self.apply_repair_op_within(partition, op, entry.ts, ranges)?;
            }
        }
        self.flush_memtables_in_order(tree)?;
        self.finish_range_rebuild(repair, &files)?;
        // The lost ranges are restored and on disk.
        self.acknowledge_open_repair(id)?;
        Ok(Some(Rebuild::Rebuilt {
            versions: base.len(),
            replayed,
            extent: RebuildExtent::Ranges,
        }))
    }
}

impl Deployment {
    /// Read journal entries with `index >= from_index` from the embedded oplog,
    /// or `None` when no journal is active. Used by the repair orchestrator to
    /// collect the entries to replay forward from a checkpoint cursor.
    pub fn oplog_read_since(&self, from_index: u64) -> StorageResult<Option<Vec<OplogEntry>>> {
        match &self.oplog {
            None => Ok(None),
            Some(oplog) => {
                let mut guard = oplog
                    .lock()
                    .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?;
                Ok(Some(guard.read_since(from_index)?))
            }
        }
    }

    /// All the store's own journal holds, for rebuilds without a checkpoint,
    /// kept from every purge until the value is dropped; `None` when the
    /// store keeps no journal.
    ///
    /// # Errors
    ///
    /// The journal cannot be read, or an entry does not decode.
    pub fn retained_journal(&self) -> StorageResult<Option<RetainedJournal>> {
        let Some(oplog) = &self.oplog else {
            return Ok(None);
        };
        let (hold, entries) = {
            let mut journal = oplog
                .lock()
                .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?;
            let first = journal.first_index();
            let hold = crate::engine::oplog_journal::JournalHold::take(&self.journal_holds, first);
            (hold, journal.read_since(first)?)
        };
        RetainedJournal::new(entries, hold).map(Some)
    }

    /// The journal index a rebuild from `checkpoint_dir` replays from: every
    /// entry below it is in every tree of the checkpoint, folded into each
    /// tree's coverage base before the trees were captured. The repair
    /// orchestrator feeds this to [`oplog_read_since`], and the journal purge
    /// keeps everything at or above it. `0` for a store without a journal.
    /// Read from the record the checkpoint was sealed with: the checkpoint is
    /// not opened, so it stays as it was.
    ///
    /// # Errors
    ///
    /// The checkpoint holds no such record, or it cannot be read; the
    /// checkpoint is not shown to be this store's
    /// ([`Self::replay_floor_of_own`]).
    ///
    /// [`oplog_read_since`]: Self::oplog_read_since
    pub fn checkpoint_replay_floor(&self, checkpoint_dir: &Path) -> StorageResult<u64> {
        self.replay_floor_of_own(checkpoint_dir)?.map_err(|why| {
            StorageError::Io(format!("no rebuild starts from {checkpoint_dir:?}: {why}"))
        })
    }

    /// [`Self::checkpoint_replay_floor`], refused where the checkpoint is not
    /// shown to be this store's: it was sealed by a store of another
    /// deployment, or by one that had none yet.
    ///
    /// # Errors
    ///
    /// The checkpoint holds no such record, or it cannot be read.
    pub fn replay_floor_of_own(
        &self,
        checkpoint_dir: &Path,
    ) -> StorageResult<Result<u64, crate::engine::rebuild::RebuildRefusal>> {
        sealed_replay_floor(
            checkpoint_dir,
            crate::engine::metadata::bound_deployment(self)?,
        )
    }

    /// Purge journal segments outside the retention window. No-op when no
    /// journal is active. Returns the number of segments removed. Called
    /// periodically by the embedded checkpoint scheduler so the journal does
    /// not grow without bound.
    /// `keep_from_index` is the WAL-replay-repair floor: the latest
    /// checkpoint's oplog cursor. Segments holding entries at or above it are
    /// kept regardless of age, so a checkpoint rebuild can always replay
    /// forward. Pass `u64::MAX` when no checkpoint exists (only the time
    /// window and the durability guard apply).
    ///
    /// Independently of the time window and the index floor, a segment
    /// holding any entry whose write is not yet persisted in its partition
    /// tree (the journal is its only copy) always survives the purge:
    /// dropping it would silently lose the write on the next crash. Durable
    /// means covered by a coverage base that is itself on disk: the purge
    /// folds the applied prefix into every tree and flushes them first.
    pub fn oplog_purge_expired(&self, now_secs: u64, keep_from_index: u64) -> StorageResult<usize> {
        match &self.oplog {
            Some(oplog) => {
                let durable_below = self.persist_coverage_base()?;
                // The fold reached every partition tree and every columnar
                // table tree, so one index bound covers them all. A build
                // without columnar support holds the journal from the first
                // row it could not apply.
                let is_durable = |entry: &OplogEntry| entry.index < durable_below;
                let mut guard = oplog
                    .lock()
                    .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?;
                // Read under the journal lock a hold is taken under.
                let keep = keep_from_index.min(self.consumer_journal_needs());
                guard.purge_expired(now_secs, keep, &is_durable)
            }
            _ => Ok(0),
        }
    }

    /// The lowest journal index needed beyond what the trees lack: a
    /// consumer registry's published floor, or an index held
    /// ([`crate::engine::oplog_journal::JournalHold`]). Read with the journal locked, the lock [`Self::hold_journal_from`]
    /// takes its hold under.
    fn consumer_journal_needs(&self) -> u64 {
        let held = self
            .journal_holds
            .lock()
            .keys()
            .next()
            .copied()
            .unwrap_or(u64::MAX);
        held.min(
            self.consumer_journal_floor
                .load(std::sync::atomic::Ordering::Acquire),
        )
    }

    /// Keep the journal from `index` on for the consumers registered to read
    /// it; `u64::MAX` when none needs any. Expiry and reclamation under a
    /// footprint limit never remove it: a store at its limit then refuses new
    /// writes rather than drop history a consumer was promised.
    pub fn set_consumer_journal_floor(&self, index: u64) {
        self.consumer_journal_floor
            .store(index, std::sync::atomic::Ordering::Release);
    }

    /// Hold the journal from `index` on until the hold drops, if the journal
    /// still holds `index`; `Ok(None)` when it no longer does. The check and
    /// the hold are made under the lock every purge takes, so a purge either
    /// ran before (and the index is gone) or keeps it.
    ///
    /// # Errors
    ///
    /// The engine keeps no journal of its own, or its lock is poisoned.
    pub fn hold_journal_from(
        &self,
        index: u64,
    ) -> StorageResult<Option<crate::engine::oplog_journal::JournalHold>> {
        let oplog = self
            .oplog
            .as_ref()
            .ok_or_else(|| StorageError::InvalidConfig("the store keeps no journal".into()))?;
        let journal = oplog
            .lock()
            .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?;
        if index < journal.first_index() {
            return Ok(None);
        }
        Ok(Some(crate::engine::oplog_journal::JournalHold::take(
            &self.journal_holds,
            index,
        )))
    }

    /// What a reader of this store's own journal needs to know of it: the
    /// directory of its segments and where they start, kept current. `None`
    /// when the store keeps no journal.
    ///
    /// # Errors
    ///
    /// The journal lock is poisoned.
    pub fn journal_location(
        &self,
    ) -> StorageResult<Option<(std::path::PathBuf, crate::oplog::RetainedFloor)>> {
        let Some(oplog) = &self.oplog else {
            return Ok(None);
        };
        let journal = oplog
            .lock()
            .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?;
        Ok(Some((
            journal.dir().to_path_buf(),
            journal.retained_floor(),
        )))
    }

    /// The index the journal's next entry receives: one past the newest a
    /// reader of it can be given. `None` when the store keeps no journal.
    ///
    /// # Errors
    ///
    /// The journal lock is poisoned.
    pub fn journal_next_index(&self) -> StorageResult<Option<u64>> {
        let Some(oplog) = &self.oplog else {
            return Ok(None);
        };
        let journal = oplog
            .lock()
            .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?;
        Ok(Some(journal.next_index()))
    }

    /// Take a fixed cut of this store's history: a view pinned below a fresh
    /// bound `B`, the first journal position `L` its continuation replays,
    /// and the join end `H` (see [`crate::engine::fixed_cut`]). Cold work:
    /// nothing is added to writes, and the journal is not searched.
    ///
    /// `L` is read first; `B` is then drawn from the commit clock, above
    /// every commit journalled before `L`. The view is qualified once every
    /// commit below `B` has finished and is durable. `H` is read after that,
    /// and every entry before it is then waited for and made durable: a late
    /// entry below `B` falls inside the join, not after it.
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidConfig`] for a store without a journal of its
    /// own; [`StorageError::CutNotReady`] when a commit is still in flight or
    /// not durable after `timeout`; a journal sync failure.
    fn fixed_cut_of(
        &self,
        scope: crate::engine::fixed_cut::CutScope,
        timeout: std::time::Duration,
    ) -> StorageResult<crate::engine::fixed_cut::FixedCut> {
        let Some(oplog) = &self.oplog else {
            if self.raft_fence().is_some() || self.group_history {
                return self.fixed_cut_of_group(scope, timeout);
            }
            return Err(StorageError::InvalidConfig(
                "a fixed cut follows the store's own journal or its group's log, and this \
                 store has neither"
                    .into(),
            ));
        };
        let journal = || {
            oplog
                .lock()
                .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))
        };
        let not_ready = |reason: String| StorageError::CutNotReady { reason };
        let repairs = self.repairs_before_cut(&scope)?;
        let first = journal()?.next_index();
        // Drawn after `first` from the clock every commit takes its timestamp
        // from, and pinned in the same step: above every journalled commit
        // before `first`.
        let (bound, pin) = self.pin_new_snapshot(|| self.next_seqno());
        let pin = pin.ok_or_else(|| not_ready("the view could not be pinned".into()))?;
        #[cfg(any(test, feature = "test-faults"))]
        if let Some(hook) = self.on_cut_bound.lock().as_mut() {
            hook();
        }
        let deadline = std::time::Instant::now() + timeout;
        // A deadline already passed leaves no time: none, not an error.
        let left = || deadline.saturating_duration_since(std::time::Instant::now());
        // A drawn timestamp is above the clock's zero.
        let below = |ts: u64| {
            ts.checked_sub(1)
                .ok_or_else(|| StorageError::Io("the commit clock drew 0".into()))
        };
        // Kept at `bound`, never lowered: the commits below it finish.
        self.pending_commits
            .await_complete_at(below(bound)?, left())
            .map_err(|ts| not_ready(format!("a commit at {ts} below the cut is in flight")))?;
        crate::engine::oplog_journal::sync_journal(oplog)?;
        if self.pending_commits.durable_floor(bound) < bound {
            return Err(not_ready("a commit below the cut is not durable".into()));
        }
        let join_end = journal()?.next_index();
        // Every entry before `join_end` drew its timestamp before this one.
        let after = self.next_seqno();
        self.pending_commits
            .await_complete_at(below(after)?, left())
            .map_err(|ts| not_ready(format!("a commit at {ts} of the join is in flight")))?;
        crate::engine::oplog_journal::sync_journal(oplog)?;
        Ok(crate::engine::fixed_cut::FixedCut {
            first,
            bound,
            join_end,
            history: self.known_cut_history()?,
            scope,
            repairs,
            _pin: pin,
        })
    }

    /// The last entry of its group's log this member applied and accounts
    /// for; `0` before any. A reader of the log stops after it: an entry past
    /// it may never commit.
    pub fn group_applied_through(&self) -> u64 {
        self.closure.lock().ledger.last_index()
    }

    /// [`Self::fixed_cut`] of a member applying its group's log. `L` is the
    /// applied prefix, and the commit ceiling of that prefix is the lowest
    /// bound the view may take. The bound and the join end come from one
    /// reading of the applied closure: every commit below its closed bound
    /// is in an entry up to the last one it accounts for. A member that
    /// applies only what the group made durable needs no sync.
    fn fixed_cut_of_group(
        &self,
        scope: crate::engine::fixed_cut::CutScope,
        timeout: std::time::Duration,
    ) -> StorageResult<crate::engine::fixed_cut::FixedCut> {
        let not_ready = |reason: String| StorageError::CutNotReady { reason };
        let repairs = self.repairs_before_cut(&scope)?;
        // With no applies running nothing moves the closed bound: it is the
        // one the Schema tree records, read as a state machine opening over
        // the store reads it.
        if self.raft_fence().is_none() {
            self.reload_closure_frontier()?;
        }
        let applied = self.closure.lock().ledger.last_index();
        let first = applied
            .checked_add(1)
            .ok_or_else(|| StorageError::Io("the applied log index overflowed".into()))?;
        let lower = if applied == 0 {
            0
        } else {
            self.commit_ceiling_through(applied)?
        };
        if !self.await_complete_through(lower, timeout) {
            return Err(not_ready(format!(
                "the group's closed bound has not passed {lower}"
            )));
        }
        // One reading: the bound and the entry it was closed by.
        let (bound, last) = {
            let state = self.closure.lock();
            (state.ledger.below(), state.ledger.last_index())
        };
        if bound <= lower {
            // A bound of none proves no empty history.
            return Err(not_ready(format!(
                "the group's closed bound {bound} is not above {lower}"
            )));
        }
        let pin = self.pin_readable_snapshot_at(bound).map_err(|oldest| {
            not_ready(format!(
                "the view at {bound} is no longer served; the oldest is {oldest}"
            ))
        })?;
        let join_end = last
            .checked_add(1)
            .ok_or_else(|| StorageError::Io("the applied log index overflowed".into()))?;
        self.qualify_group_cut(&scope, join_end)?;
        Ok(crate::engine::fixed_cut::FixedCut {
            first,
            bound,
            join_end,
            history: self.known_cut_history()?,
            scope,
            repairs,
            _pin: pin,
        })
    }

    /// Refuse a group member's cut of `scope` whose view a tree it is read
    /// from does not physically hold as the closure says: every entry below
    /// `join_end` applied, none beyond installed into it. The closure ledger
    /// lives in the Schema tree, which can stand further along than another
    /// tree after a reopen, and a partition installed from a peer ahead of
    /// the applies holds the entries up to its copy's position as rows below
    /// every commit, which a view at the bound would show whatever their
    /// commit timestamps.
    ///
    /// A running member is asked with its applies paused; a store with none
    /// running is qualified by the durable coverage of those trees alone.
    ///
    /// # Errors
    ///
    /// [`StorageError::CutNotReady`] when it is not held so, yet.
    fn qualify_group_cut(
        &self,
        scope: &crate::engine::fixed_cut::CutScope,
        join_end: u64,
    ) -> StorageResult<()> {
        let partition = scope.partition();
        let tree = scope.tree()?;
        let not_ready = |reason: String| StorageError::CutNotReady { reason };
        if self.is_under_repair(tree) {
            return Err(not_ready(format!(
                "the {} partition is under repair",
                partition.name()
            )));
        }
        let Some(fence) = self.raft_fence() else {
            let coverage = self.raft_coverage()?;
            for tree in scope.trees()? {
                let held = coverage.base_of(tree);
                if held != Some(join_end) {
                    return Err(not_ready(format!(
                        "the {} tree is shown to hold its group's log through {}, not through \
                         entry {} the closure accounts for; open it as a member until its trees \
                         hold the entries",
                        tree.part.name(),
                        held.unwrap_or(0),
                        join_end - 1
                    )));
                }
            }
            return Ok(());
        };
        let mut trees = scope.trees()?;
        let mut verdict = Ok(());
        fence.with_applies_paused(&mut |applies, _| {
            if applies.next() < join_end {
                verdict = Err(not_ready(format!(
                    "the applies stand at entry {}, behind the closure's {}",
                    applies.next(),
                    join_end
                )));
            } else if let Some(ahead) = trees.find(|tree| applies.floor(*tree) > applies.next()) {
                verdict = Err(not_ready(format!(
                    "the {} partition was installed at entry {}, ahead of the applies at {}",
                    ahead.part.name(),
                    applies.floor(ahead),
                    applies.next()
                )));
            }
            Ok(())
        })?;
        verdict
    }

    /// Read `cut`'s continuation from this store's own journal at `from`:
    /// at most `max_entries` entries, within `budget`, only of entries
    /// applied and durable. An entry not yet applied may still be refused by
    /// its operation binding, and one not yet durable may be lost: neither
    /// is handed over until it is settled.
    ///
    /// The journal is held from `from` for the read only, and its lock only
    /// while the hold and the readable end are taken: the segments are read
    /// without it.
    ///
    /// # Errors
    ///
    /// [`StorageError::RetentionLost`] when `from` is no longer held;
    /// [`StorageError::InvalidConfig`] for a store without a journal; see
    /// [`Self::cut_read_log`].
    pub fn cut_read<'b>(
        &self,
        cut: &crate::engine::fixed_cut::FixedCut,
        from: u64,
        max_entries: usize,
        budget: &'b coordinode_core::budget::QueryBudget,
    ) -> StorageResult<(
        crate::engine::fixed_cut::CutRead,
        coordinode_core::budget::MemoryCharge<'b>,
    )> {
        self.held_cut(cut)?;
        let (Some(oplog), Some(coverage)) = (&self.oplog, &self.coverage) else {
            return Err(StorageError::InvalidConfig(
                "the store keeps no journal".into(),
            ));
        };
        let (_hold, dir, until) = {
            let journal = oplog
                .lock()
                .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?;
            let first_retained = journal.first_index();
            if from < first_retained {
                return Err(StorageError::RetentionLost {
                    requested: from,
                    first_retained,
                });
            }
            let hold = crate::engine::oplog_journal::JournalHold::take(&self.journal_holds, from);
            // Applied in a contiguous prefix and durable: every entry below
            // both is settled.
            let until = journal.durable_below().min(coverage.applied_prefix());
            (hold, journal.dir().to_path_buf(), until)
        };
        self.cut_read_log(cut, &[dir], from, until, max_entries, budget)
    }

    /// Read the committed units of this store's own journal from `from`, for
    /// a change feed: at most `max_entries` entries, within `budget`, only of
    /// entries applied and durable, every unit whole with all its
    /// operations. An entry not yet applied may still be refused by its
    /// operation binding, and one not yet durable may be lost: neither is
    /// handed over until it is settled. The units keep their memory charged
    /// to `budget` through the returned charge.
    ///
    /// The journal is held from `from` for the read only; a reader's position
    /// does not keep it.
    ///
    /// # Errors
    ///
    /// [`StorageError::RetentionLost`] when `from` is no longer held;
    /// [`StorageError::InvalidConfig`] for a store without a journal;
    /// [`StorageError::Budget`] when the first entry does not fit the budget
    /// on its own; a confirmed entry that cannot be read.
    pub fn change_read<'b>(
        &self,
        from: u64,
        max_entries: usize,
        budget: &'b coordinode_core::budget::QueryBudget,
    ) -> StorageResult<(
        crate::engine::change_feed::ChangeRead,
        coordinode_core::budget::MemoryCharge<'b>,
    )> {
        self.journal_change_read(from, max_entries, budget, None)
    }

    /// [`Self::change_read`] with the selections `follower`'s interest made
    /// of the entries read, when a follower is given.
    fn journal_change_read<'b>(
        &self,
        from: u64,
        max_entries: usize,
        budget: &'b coordinode_core::budget::QueryBudget,
        follower: Option<&crate::engine::decoded_log::ChangeFollower>,
    ) -> StorageResult<(
        crate::engine::change_feed::ChangeRead,
        coordinode_core::budget::MemoryCharge<'b>,
    )> {
        let (Some(oplog), Some(coverage)) = (&self.oplog, &self.coverage) else {
            return Err(StorageError::InvalidConfig(
                "the store keeps no journal".into(),
            ));
        };
        let (_hold, log, until) = {
            let journal = oplog
                .lock()
                .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?;
            let first_retained = journal.first_index();
            if from < first_retained {
                return Err(StorageError::RetentionLost {
                    requested: from,
                    first_retained,
                });
            }
            let hold = crate::engine::oplog_journal::JournalHold::take(&self.journal_holds, from);
            let until = journal.durable_below().min(coverage.applied_prefix());
            let log = self.decoded_log(
                &[journal.dir().to_path_buf()],
                Some(journal.retained_floor()),
            );
            (hold, log, until)
        };
        self.change_read_of(&log, from, until, max_entries, budget, follower)
    }

    /// The decoded entries of the log in `dirs`, shared by every change-feed
    /// reader of it: made on first use, with `floor` when its writer is this
    /// store's own journal, or with what the log's writer registered
    /// ([`Self::register_log`]).
    pub(crate) fn decoded_log(
        &self,
        dirs: &[PathBuf],
        floor: Option<crate::oplog::RetainedFloor>,
    ) -> Arc<crate::engine::decoded_log::DecodedLog> {
        let mut key = dirs.to_vec();
        key.sort();
        let mut logs = self.decoded_logs.lock();
        if let Some(log) = logs.get(&key) {
            return Arc::clone(log);
        }
        let floor = floor.or_else(|| {
            let floors = self.log_floors.lock();
            dirs.iter().find_map(|dir| floors.get(dir).cloned())
        });
        let log = Arc::new(crate::engine::decoded_log::DecodedLog::new(
            key.clone(),
            floor,
            Arc::clone(&self.decoded_memory),
        ));
        logs.insert(key, Arc::clone(&log));
        log
    }

    /// Record that a writer of this store keeps a log in `dirs` and publishes
    /// `floor` for it: where the log starts and how often it was cut back.
    /// Change feeds reading the log then know a segment rewritten by a cut
    /// from the one it replaced. Call it before any feed reads the log.
    pub fn register_log(&self, dirs: &[PathBuf], floor: crate::oplog::RetainedFloor) {
        let mut floors = self.log_floors.lock();
        for dir in dirs {
            floors.insert(dir.clone(), floor.clone());
        }
    }

    /// Set how many bytes of decoded log entries the store holds for its
    /// change feeds, across its logs (`cdc_buffer_bytes`). A lower target
    /// lets go of the oldest held entries now; entries readers still hold
    /// stay charged until they let go.
    pub fn set_change_feed_cache_bytes(&self, bytes: usize) {
        let lowered = bytes < self.decoded_memory.set_target(bytes);
        for log in self.decoded_logs.lock().values() {
            log.trim(lowered);
        }
    }

    /// The target of the decoded entries held for change feeds, and what
    /// they take now, those only readers still hold included.
    pub fn change_feed_cache_bytes(&self) -> (usize, usize) {
        (self.decoded_memory.target(), self.decoded_memory.held())
    }

    /// The decoded entries of `log` from `from` below `until`, at most
    /// `max_entries`: shared with every reader of the log, none charged to
    /// `budget` but those the store cannot hold, which the read decodes
    /// within what `budget` has left and keeps charged through the returned
    /// charge.
    pub(crate) fn change_read_of<'b>(
        &self,
        log: &Arc<crate::engine::decoded_log::DecodedLog>,
        from: u64,
        until: u64,
        max_entries: usize,
        budget: &'b coordinode_core::budget::QueryBudget,
        follower: Option<&crate::engine::decoded_log::ChangeFollower>,
    ) -> StorageResult<(
        crate::engine::change_feed::ChangeRead,
        coordinode_core::budget::MemoryCharge<'b>,
    )> {
        if follower.is_some_and(|f| !f.follows_log(log)) {
            return Err(StorageError::InvalidConfig(
                "the change follower follows another log than the read's".into(),
            ));
        }
        let mut charge = budget.empty_charge();
        let mut selections = Vec::new();
        let (entries, next) = if from < until && max_entries > 0 {
            // What the read itself holds while it runs, as a read of the log
            // always did: a segment's read buffer, the one path it holds, and
            // a point read of the deployment's records deciding a unit's
            // operation binding (a marker of an empty value under a short key).
            let marker = crate::engine::operations::skipped_unit_key(
                coordinode_core::txn::operation::LogPosition { index: 0, sub: 0 },
            )
            .len() as u64;
            let (fixed, per_record_byte) =
                scan_hold_terms(self.system_tree(Partition::Deployment)?);
            // Runs are bounded by the tree's levels: far below u64::MAX.
            let working = crate::oplog::segment::FRAME_CURSOR_BUFFER as u64
                + READER_PATH_ROOM
                + fixed
                + per_record_byte * marker;
            charge.grow(working).map_err(StorageError::Budget)?;
            let mut reader = crate::engine::decoded_log::Reader {
                budget,
                charge: &mut charge,
            };
            let read = log.read(self, from, until, max_entries, &mut reader);
            // The selection a followed interest made of each entry, made once
            // for all its followers.
            let read = read.and_then(|(entries, next)| {
                if let Some(follower) = follower {
                    selections = log.select(follower, &entries, &mut reader)?;
                }
                Ok((entries, next))
            });
            charge.shrink(working);
            read?
        } else {
            (Vec::new(), from)
        };
        Ok((
            crate::engine::change_feed::ChangeRead {
                entries,
                next,
                selections,
            },
            charge,
        ))
    }

    /// A follower of `interest` on this store's journal: while some
    /// follower of an interest lives, reads of it given the follower select
    /// each unit once for all of them. Drop it when the reader leaves.
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidConfig`] for a store without a journal.
    pub fn follow_changes(
        &self,
        interest: &crate::engine::change_feed::Interest,
    ) -> StorageResult<crate::engine::decoded_log::ChangeFollower> {
        let oplog = self
            .oplog
            .as_ref()
            .ok_or_else(|| StorageError::InvalidConfig("the store keeps no journal".into()))?;
        let (dir, floor) = {
            let journal = oplog
                .lock()
                .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?;
            (journal.dir().to_path_buf(), journal.retained_floor())
        };
        Ok(self.decoded_log(&[dir], Some(floor)).follow(interest))
    }

    /// [`Self::follow_changes`] on the log segments in `dirs`: the consensus
    /// log of the group this store applies.
    pub fn follow_changes_log(
        &self,
        dirs: &[PathBuf],
        interest: &crate::engine::change_feed::Interest,
    ) -> crate::engine::decoded_log::ChangeFollower {
        self.decoded_log(dirs, None).follow(interest)
    }

    /// [`Self::change_read`] over the log segments in `dirs`, from `from` up
    /// to (not including) `until`, the end of what is confirmed: the
    /// consensus log of the group this store applies, read up to the last
    /// entry it applied.
    ///
    /// # Errors
    ///
    /// As [`Self::change_read`].
    pub fn change_read_log<'b>(
        &self,
        dirs: &[std::path::PathBuf],
        from: u64,
        until: u64,
        max_entries: usize,
        budget: &'b coordinode_core::budget::QueryBudget,
    ) -> StorageResult<(
        crate::engine::change_feed::ChangeRead,
        coordinode_core::budget::MemoryCharge<'b>,
    )> {
        let log = self.decoded_log(dirs, None);
        self.change_read_of(&log, from, until, max_entries, budget, None)
    }

    /// A change cursor at `position` of this store's journal, for
    /// `interest`: where a reader that holds everything before `position`
    /// continues, as a registered consumer's acknowledged position says.
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidConfig`] while the store's history is not
    /// known.
    pub fn change_cursor_at(
        &self,
        position: u64,
        interest: crate::engine::change_feed::Interest,
    ) -> StorageResult<crate::engine::change_feed::ChangeCursor> {
        let history = self.cut_history()?.ok_or_else(|| {
            StorageError::InvalidConfig("the store's history is not known yet".into())
        })?;
        Ok(crate::engine::change_feed::ChangeCursor::new(
            history, interest, position,
        ))
    }

    /// A change cursor after every entry of this store's journal applied now:
    /// a reader starting here gets what commits from now on. Entries apply
    /// out of journal order, so an earlier entry may still be applying when a
    /// later one has applied and returned to its writer; the cursor waits for
    /// those and comes after them all. The journal is synced first, so an
    /// entry applied under a volatile level is behind the cursor too.
    ///
    /// # Errors
    ///
    /// As [`Self::change_cursor_at`]; [`StorageError::InvalidConfig`] for a
    /// store without a journal; [`StorageError::Io`] when the journal cannot
    /// be synced, or an earlier entry does not finish applying within
    /// [`CURSOR_APPLY_WAIT`].
    pub fn change_cursor_at_end(
        &self,
        interest: crate::engine::change_feed::Interest,
    ) -> StorageResult<crate::engine::change_feed::ChangeCursor> {
        let (Some(oplog), Some(coverage)) = (&self.oplog, &self.coverage) else {
            return Err(StorageError::InvalidConfig(
                "the store keeps no journal".into(),
            ));
        };
        crate::engine::oplog_journal::sync_journal(oplog)?;
        let applied = coverage.prefix_past_applied(CURSOR_APPLY_WAIT).ok_or_else(|| {
            StorageError::Io(format!(
                "an entry before the cursor did not finish applying within {CURSOR_APPLY_WAIT:?}"
            ))
        })?;
        let end = {
            let journal = oplog
                .lock()
                .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?;
            journal.durable_below().min(applied)
        };
        self.change_cursor_at(end, interest)
    }

    /// Read the feed from `cursor`: the units of at most `max_entries`
    /// journal entries, within `budget`, each whole with the events of it
    /// the cursor's interest takes, and the cursor to continue from. A
    /// reader's position keeps nothing of the journal: one that falls
    /// behind what it holds is told so.
    ///
    /// # Errors
    ///
    /// [`StorageError::ChangeCursor`] for a cursor of another history;
    /// [`StorageError::RetentionLost`] when the journal no longer holds the
    /// cursor's position; [`StorageError::ChangeFeedUnsupported`] for a unit
    /// the feed cannot project; see [`Self::change_read`]. On any of them
    /// nothing is handed over and the cursor stays valid.
    ///
    /// A reader that reads again and again passes the `follower` it holds
    /// for the cursor's interest ([`Self::follow_changes`]): every follower
    /// of the interest then shares what it selects of each unit.
    /// [`StorageError::InvalidConfig`] for a follower of another interest
    /// or log.
    pub fn read_changes<'b>(
        &self,
        cursor: &crate::engine::change_feed::ChangeCursor,
        max_entries: usize,
        budget: &'b coordinode_core::budget::QueryBudget,
        follower: Option<&crate::engine::decoded_log::ChangeFollower>,
    ) -> StorageResult<(
        crate::engine::change_feed::ChangeBatch,
        coordinode_core::budget::MemoryCharge<'b>,
    )> {
        self.check_cursor_history(cursor)?;
        Self::check_follower(cursor, follower)?;
        let (read, mut charge) =
            self.journal_change_read(cursor.position(), max_entries, budget, follower)?;
        let batch = Self::batch_of(
            cursor,
            &read,
            &mut charge,
            &mut crate::engine::change_feed::Unencoded,
        )?;
        Ok((batch, charge))
    }

    /// [`Self::read_changes`] over the log segments in `dirs`, up to (not
    /// including) `until`: the consensus log of the group this store
    /// applies, read up to the last entry it applied.
    ///
    /// # Errors
    ///
    /// As [`Self::read_changes`].
    pub fn read_changes_log<'b>(
        &self,
        cursor: &crate::engine::change_feed::ChangeCursor,
        dirs: &[std::path::PathBuf],
        until: u64,
        max_entries: usize,
        budget: &'b coordinode_core::budget::QueryBudget,
        follower: Option<&crate::engine::decoded_log::ChangeFollower>,
    ) -> StorageResult<(
        crate::engine::change_feed::ChangeBatch,
        coordinode_core::budget::MemoryCharge<'b>,
    )> {
        self.read_changes_log_encoded(
            cursor,
            dirs,
            until,
            max_entries,
            budget,
            &mut crate::engine::change_feed::Unencoded,
            follower,
        )
    }

    /// [`Self::read_changes_log`] for a reader that holds its own form of
    /// the batch with it, as `encoding` says what each unit and event of
    /// that form takes: the batch stops where the events and their form no
    /// longer fit the budget together, and the returned charge holds both.
    /// The entries are decoded once for every reader of the log and shared;
    /// only this reader's events and their form are charged to `budget`.
    ///
    /// # Errors
    ///
    /// As [`Self::read_changes_log`].
    #[allow(clippy::too_many_arguments)]
    pub fn read_changes_log_encoded<'b>(
        &self,
        cursor: &crate::engine::change_feed::ChangeCursor,
        dirs: &[std::path::PathBuf],
        until: u64,
        max_entries: usize,
        budget: &'b coordinode_core::budget::QueryBudget,
        encoding: &mut impl crate::engine::change_feed::ChangeEncoding,
        follower: Option<&crate::engine::decoded_log::ChangeFollower>,
    ) -> StorageResult<(
        crate::engine::change_feed::ChangeBatch,
        coordinode_core::budget::MemoryCharge<'b>,
    )> {
        self.check_cursor_history(cursor)?;
        Self::check_follower(cursor, follower)?;
        let log = self.decoded_log(dirs, None);
        let (read, mut charge) = self.change_read_of(
            &log,
            cursor.position(),
            until,
            max_entries,
            budget,
            follower,
        )?;
        let batch = Self::batch_of(cursor, &read, &mut charge, encoding)?;
        Ok((batch, charge))
    }

    /// Refuse a follower of another interest than the cursor's.
    fn check_follower(
        cursor: &crate::engine::change_feed::ChangeCursor,
        follower: Option<&crate::engine::decoded_log::ChangeFollower>,
    ) -> StorageResult<()> {
        if follower.is_some_and(|f| f.interest() != cursor.interest()) {
            return Err(StorageError::InvalidConfig(
                "the change follower follows another interest than the cursor".into(),
            ));
        }
        Ok(())
    }

    /// Refuse a cursor whose positions count another log than this store's.
    fn check_cursor_history(
        &self,
        cursor: &crate::engine::change_feed::ChangeCursor,
    ) -> StorageResult<()> {
        if self.cut_history()? != Some(cursor.history()) {
            return Err(crate::engine::change_feed::CursorError::OtherHistory.into());
        }
        Ok(())
    }

    /// The batch `read` hands a reader at `cursor`, its events charged to
    /// `charge`: it stops inside a unit when the charge refuses an event, and
    /// its cursor continues there.
    fn batch_of(
        cursor: &crate::engine::change_feed::ChangeCursor,
        read: &crate::engine::change_feed::ChangeRead,
        charge: &mut coordinode_core::budget::MemoryCharge<'_>,
        encoding: &mut impl crate::engine::change_feed::ChangeEncoding,
    ) -> StorageResult<crate::engine::change_feed::ChangeBatch> {
        use crate::engine::change_feed::{ChangeBatch, ChangeCursor, ReadPlace, unit_changes_from};
        let (units, stopped) = unit_changes_from(
            read.selected_units(),
            cursor.interest(),
            ReadPlace {
                entry: cursor.position(),
                within: cursor.within_entry(),
            },
            charge,
            encoding,
        )?;
        let next = match stopped {
            Some(place) => ChangeCursor::within(
                cursor.history(),
                cursor.interest().clone(),
                place.entry,
                place.within,
            ),
            None => ChangeCursor::new(cursor.history(), cursor.interest().clone(), read.next),
        };
        Ok(ChangeBatch::read_from(cursor.clone(), units, next))
    }

    /// The units of one entry for a change feed, read in place and appended
    /// to `units`, each decoded within what is left of `pool`. A data change
    /// recorded outside a unit carries no effect context and cannot be
    /// projected, so it fails the read rather than vanish from the feed.
    pub(crate) fn change_units_of_entry(
        &self,
        entry: &crate::oplog::OplogEntryRef<'_>,
        pool: &mut crate::engine::fixed_cut::EntryPool,
        units: &mut Vec<crate::engine::change_feed::ChangeUnit>,
    ) -> Result<(), EntryOutcome> {
        use crate::oplog::OplogOpRef;
        let unsupported = |what: &str| {
            EntryOutcome::Failed(StorageError::ChangeFeedUnsupported {
                reason: format!("entry {} carries {what}", entry.index),
            })
        };
        let mut sub = 0u32;
        for op in &entry.ops {
            let frame = match op {
                OplogOpRef::Unit { frame } => *frame,
                OplogOpRef::Insert { .. }
                | OplogOpRef::Delete { .. }
                | OplogOpRef::Merge { .. }
                | OplogOpRef::RemoveRange { .. } => return Err(unsupported("a raw row change")),
                OplogOpRef::ColumnarInsert { .. } => return Err(unsupported("a columnar insert")),
                // Index entries and framing: nothing a feed projects.
                OplogOpRef::Derive { .. }
                | OplogOpRef::Noop
                | OplogOpRef::RaftTruncation { .. }
                | OplogOpRef::RaftEntry { .. }
                | OplogOpRef::Namespace { .. } => continue,
            };
            let position = next_unit(entry.index, &mut sub)?;
            let (unit, expanded) = decode_unit_rows(frame, pool)?;
            keep_decoded(&unit.mutations, expanded, pool)?;
            // Any unit may have taken no effect: a bound one refused, or a
            // repeat of a proposal applied before.
            let refused = crate::engine::operations::unit_skipped(self, position)
                .map_err(EntryOutcome::Failed)?;
            // The unit's namespace, by its marker. A unit naming several
            // would mix their keys in one projection, which names no
            // namespace per event.
            let namespace = namespace_named_by(&unit.mutations)
                .map_err(|SeveralNamespaces| unsupported(SeveralNamespaces::WHAT))?;
            let mut mutations = unit.mutations;
            if refused {
                mutations.clear();
            }
            grow_batch(units, pool)?;
            units.push(crate::engine::change_feed::ChangeUnit {
                position,
                commit_ts: unit.commit_ts.as_raw(),
                refused,
                namespace,
                mutations,
            });
        }
        Ok(())
    }

    /// Read `cut`'s continuation from the log segments in `dirs`, from
    /// `from` up to (not including) `until`, the end of what is confirmed:
    /// at most `max_entries` entries, within `budget`. The units handed over
    /// keep their memory charged to `budget` through the returned charge.
    ///
    /// Frames are read one at a time, each frame's length checked against
    /// the budget before its payload is read and each unit decoded within
    /// what is left of it, so the read holds no more than it hands over plus
    /// one frame. A read stops before an entry that does not fit, which a
    /// later read with more room takes. Every confirmed entry is either
    /// handed over or accounted for: one the log no longer holds is
    /// [`StorageError::RetentionLost`], one it holds but cannot read an
    /// error, never an empty read as if nothing were there yet.
    ///
    /// # Errors
    ///
    /// [`StorageError::CutLost`] for a cut this store does not hold;
    /// [`StorageError::RetentionLost`] when the log no longer holds the next
    /// entry; [`StorageError::Budget`] when the first entry does not fit the
    /// budget on its own; a confirmed entry that cannot be read; see
    /// [`Self::cut_units_of`]. On any of them the read hands nothing over.
    pub fn cut_read_log<'b>(
        &self,
        cut: &crate::engine::fixed_cut::FixedCut,
        dirs: &[std::path::PathBuf],
        from: u64,
        until: u64,
        max_entries: usize,
        budget: &'b coordinode_core::budget::QueryBudget,
    ) -> StorageResult<(
        crate::engine::fixed_cut::CutRead,
        coordinode_core::budget::MemoryCharge<'b>,
    )> {
        self.check_cut_history(cut)?;
        let mut units = Vec::new();
        let (next, charge) = self.read_log_units(
            dirs,
            from,
            until,
            max_entries,
            budget,
            &mut units,
            |entry, pool, units| self.units_of_entry(cut, entry, pool, units),
        )?;
        Ok((crate::engine::fixed_cut::CutRead { units, next }, charge))
    }

    /// Read the log segments in `dirs` from `from` up to (not including)
    /// `until`: at most `max_entries` entries, within `budget`, each entry
    /// turned into units by `units_of` and appended to `units`. Returns the
    /// position after the last entry read and the charge the units keep.
    ///
    /// Frames are read one at a time, each frame's length checked against
    /// the budget before its payload is read and each unit decoded within
    /// what is left of it, so the read holds no more than it hands over plus
    /// one frame. A read stops before an entry that does not fit, which a
    /// later read with more room takes. Every confirmed entry is either
    /// handed over or accounted for: one the log no longer holds is
    /// [`StorageError::RetentionLost`], one it holds but cannot read an
    /// error, never an empty read as if nothing were there yet.
    #[allow(clippy::too_many_arguments)]
    fn read_log_units<'b, U>(
        &self,
        dirs: &[std::path::PathBuf],
        from: u64,
        until: u64,
        max_entries: usize,
        budget: &'b coordinode_core::budget::QueryBudget,
        units: &mut Vec<U>,
        mut units_of: impl FnMut(
            &crate::oplog::OplogEntryRef<'_>,
            &mut crate::engine::fixed_cut::EntryPool,
            &mut Vec<U>,
        ) -> Result<(), EntryOutcome>,
    ) -> StorageResult<(u64, coordinode_core::budget::MemoryCharge<'b>)> {
        use crate::oplog::segment::{FRAME_CURSOR_BUFFER, FrameCursor};
        // A segment's read buffer, the one path a search holds, and a point
        // read of the deployment's records deciding a unit's operation
        // binding: a marker of an empty value under a short key.
        let marker = crate::engine::operations::skipped_unit_key(
            coordinode_core::txn::operation::LogPosition { index: 0, sub: 0 },
        )
        .len() as u64;
        let (fixed, per_record_byte) = scan_hold_terms(self.system_tree(Partition::Deployment)?);
        // Runs are bounded by the tree's levels: far below u64::MAX.
        let reader =
            FRAME_CURSOR_BUFFER as u64 + READER_PATH_ROOM + fixed + per_record_byte * marker;
        let mut charge = budget.empty_charge();
        charge.grow(reader).map_err(StorageError::Budget)?;
        let mut read = LogRead {
            budget,
            charge,
            reader,
            next: from,
            until,
            taken: 0,
            max_entries,
        };
        while read.wants_more() {
            let at = read.next;
            let (held_from, holding) = crate::oplog::tailer::segment_holding(dirs, at)?;
            let Some((_, path)) = holding else {
                return Err(StorageError::RetentionLost {
                    requested: at,
                    first_retained: held_from.unwrap_or(until),
                });
            };
            #[cfg(test)]
            if let Some(hook) = self.on_segment_found.lock().as_mut() {
                hook(&path);
            }
            let mut frames = match FrameCursor::open(&path) {
                Ok(frames) => frames,
                // Purged since it was found: whether the entry is gone is
                // read from the log as it stands now.
                Err(_) if !path.exists() => continue,
                Err(e) => return Err(e),
            };
            if !read.take_segment(&mut frames, units, &mut units_of)? {
                break;
            }
            if read.next == at {
                return Err(confirmed_entry_missing(dirs, at, until));
            }
        }
        read.charge.shrink(reader);
        Ok((read.next, read.charge))
    }
}

impl StorageEngine {
    /// Take a fixed cut of this store's history for `scope`'s rows in this
    /// engine's namespace: a view pinned below a fresh bound `B`, the first
    /// journal position `L` its continuation replays, and the join end `H`
    /// (see [`crate::engine::fixed_cut`]). Cold work: nothing is added to
    /// writes, and the journal is not searched. The view and the units of
    /// the continuation are of this namespace only.
    ///
    /// `L` is read first; `B` is then drawn from the commit clock, above
    /// every commit journalled before `L`. The view is qualified once every
    /// commit below `B` has finished and is durable. `H` is read after that,
    /// and every entry before it is then waited for and made durable: a late
    /// entry below `B` falls inside the join, not after it.
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidConfig`] for a store without a journal of its
    /// own; [`StorageError::CutNotReady`] when a commit is still in flight or
    /// not durable after `timeout`; a journal sync failure.
    pub fn fixed_cut(
        &self,
        scope: crate::engine::fixed_cut::CutScope,
        timeout: std::time::Duration,
    ) -> StorageResult<crate::engine::fixed_cut::FixedCut> {
        self.fixed_cut_of(scope.in_namespace(self.namespace()), timeout)
    }

    /// The position `resume` names in this store's log, where reading of
    /// `scope`'s rows in this engine's namespace goes on after a cut's join.
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidConfig`] for a position of another history or
    /// reached for another scope or namespace: it counts entries of another
    /// log, or the consumer's state covers other rows.
    pub fn resume_position(
        &self,
        resume: &crate::engine::fixed_cut::CutResume,
        scope: &crate::engine::fixed_cut::CutScope,
    ) -> StorageResult<u64> {
        if self.cut_history()? != Some(resume.history) {
            return Err(StorageError::InvalidConfig(
                "the position is of another history".into(),
            ));
        }
        if resume.scope != scope.clone().in_namespace(self.namespace()) {
            return Err(StorageError::InvalidConfig(
                "the position was reached for another scope".into(),
            ));
        }
        Ok(resume.next)
    }

    /// Refuse `cut` taken in another namespace than this engine's.
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidConfig`].
    fn cut_of_namespace(&self, cut: &crate::engine::fixed_cut::FixedCut) -> StorageResult<()> {
        if cut.scope.namespace() != Some(self.namespace()) {
            return Err(StorageError::InvalidConfig(
                "the cut was taken in another namespace".into(),
            ));
        }
        Ok(())
    }

    /// One page of `cut`'s view: the rows of its scope in key order, past
    /// `after` when given, at most `max_rows` of them, within `budget`; the
    /// rows keep their memory charged to it through the returned charge.
    /// The read starts at `after`, not at the scope's start, so a page costs
    /// what it hands over, and a row's size is checked before it is copied.
    ///
    /// # Errors
    ///
    /// [`StorageError::CutLost`] for a cut this store does not hold;
    /// [`StorageError::Budget`] for a first row that does not fit the budget
    /// on its own; the view no longer readable, or a read that fails.
    pub fn cut_page<'b>(
        &self,
        cut: &crate::engine::fixed_cut::FixedCut,
        after: Option<&[u8]>,
        max_rows: usize,
        budget: &'b coordinode_core::budget::QueryBudget,
    ) -> StorageResult<(
        crate::engine::fixed_cut::CutRows,
        coordinode_core::budget::MemoryCharge<'b>,
    )> {
        let (rows, last, mut charge) =
            self.cut_page_where(cut, after, max_rows, budget, |_, _| Ok(true))?;
        // Every row read is in the page: its last key is not kept beside it.
        if let Some(last) = last {
            charge.shrink(last.len() as u64);
        }
        Ok((rows, charge))
    }

    /// [`Self::cut_page`] keeping only the rows `keep` takes: at most
    /// `max_rows` rows of the view are read, the ones `keep` refuses are not
    /// copied, and the last key read is handed back with them, where the
    /// next page goes on from. A page that read rows and kept none of them
    /// is not the end of the view: only a page that read none is. The last
    /// key read is charged to `budget` with the rows.
    ///
    /// # Errors
    ///
    /// As [`Self::cut_page`]; an error `keep` returns.
    #[allow(clippy::type_complexity)]
    pub fn cut_page_where<'b>(
        &self,
        cut: &crate::engine::fixed_cut::FixedCut,
        after: Option<&[u8]>,
        max_rows: usize,
        budget: &'b coordinode_core::budget::QueryBudget,
        mut keep: impl FnMut(&[u8], &[u8]) -> StorageResult<bool>,
    ) -> StorageResult<(
        crate::engine::fixed_cut::CutRows,
        Option<Vec<u8>>,
        coordinode_core::budget::MemoryCharge<'b>,
    )> {
        use std::ops::Bound;
        self.held_cut(cut)?;
        self.cut_of_namespace(cut)?;
        self.scope_view_intact(cut)?;
        self.check_snapshot_retained(cut.scope.partition(), cut.bound)?;
        let prefix = cut.scope.prefix();
        let lo = match after {
            // A key at or past the prefix's start: the page goes on after it.
            Some(after) if after >= prefix => Bound::Excluded(after),
            _ => Bound::Included(prefix),
        };
        let hi = cut.scope.end().map_or(Bound::Unbounded, Bound::Excluded);
        let mut charge = budget.empty_charge();
        let mut page = crate::engine::fixed_cut::CutRows::default();
        let refused = || {
            // What did not fit is not known: a scan's next row.
            StorageError::Budget(budget.out_of_memory(0))
        };
        // What the scan holds while the page is read, for the tree's runs as
        // they stand and the longest row the page can then still take.
        let room = budget.memory_left();
        let Some((scan, longest)) = self.scan_room(cut.scope.partition(), room)? else {
            return Err(refused());
        };
        charge.grow(scan).map_err(StorageError::Budget)?;
        // The last row read, kept or not: shared with the block it was read
        // from until it is handed back. `read` counts the rows before it.
        let mut last = None;
        for (read, row) in self
            .cut_rows_at(cut.scope.partition(), lo, hi, cut.bound)?
            .enumerate()
        {
            if read >= max_rows {
                break;
            }
            // Shared with the block they were read from: nothing is copied
            // until the row is known to fit.
            let (key, value) = row?;
            // Slices of memory that exists: their lengths fit in u64.
            let row = (key.len() + value.len()) as u64;
            // A row longer than the scan was given room for is not taken.
            if row > longest {
                if read == 0 {
                    return Err(refused());
                }
                break;
            }
            if keep(&key, &value)? {
                // Copied into the page's blocks; the budget is asked only
                // when a block or the index has to grow.
                if let Err(stop) = page.push(&key, &value, &mut charge, budget) {
                    if read == 0 {
                        return Err(StorageError::Budget(stop));
                    }
                    break;
                }
            }
            last = Some(key);
        }
        charge.shrink(scan);
        // A repair that replaced the tree while the page was read leaves
        // rows of another copy in it: the page is not handed over.
        self.scope_view_intact(cut)?;
        let last = match last {
            Some(key) => {
                // Slices of memory that exists: their lengths fit in u64.
                charge
                    .grow(key.len() as u64)
                    .map_err(StorageError::Budget)?;
                Some(key.to_vec())
            }
            None => None,
        };
        Ok((page, last, charge))
    }

    /// The rows of `partition` in `(lo, hi)` at `bound`, in key order, as a
    /// cut reads them: a cut of node rows reads the versions of temporal
    /// nodes too, which their timeline holds.
    fn cut_rows_at<'s>(
        &'s self,
        partition: Partition,
        lo: std::ops::Bound<&[u8]>,
        hi: std::ops::Bound<&[u8]>,
        bound: lsm_tree::SeqNo,
    ) -> StorageResult<Box<dyn Iterator<Item = StoredRow> + 's>> {
        let own = self
            .scan_range_at(partition, lo, hi, bound)?
            .map(|guard| guard.into_inner().map_err(StorageError::from));
        if partition != Partition::Node {
            return Ok(Box::new(own));
        }
        // A copy of a temporal node's state is no node row.
        let own = own.filter(|row| {
            row.as_ref().map_or(true, |(_, value)| {
                !coordinode_core::graph::node_history::is_node_copy(value)
            })
        });
        self.check_snapshot_retained(Partition::NodeHistory, bound)?;
        let versions = self
            .scan_range_at(Partition::NodeHistory, lo, hi, bound)?
            .map(|guard| guard.into_inner().map_err(StorageError::from))
            .filter(|row| {
                row.as_ref().map_or(true, |(key, _)| {
                    Partition::of_node_row(key) == Partition::NodeHistory
                })
            });
        Ok(Box::new(crate::engine::fixed_cut::OrderedMerge::new(
            own, versions,
        )))
    }

    /// Refuse `cut` once a tree of its scope no longer holds the copy the view
    /// was taken of: a repair of it began since, whether it still runs (the
    /// tree is cleared or holds a copy partly installed) or replaced it. The
    /// floor of a replaced tree does not tell: it comes down again once the
    /// tree serves the views of the group's log
    /// ([`Deployment::serve_replaced_trees`]), and pages of two copies are no
    /// one view, whatever each copy serves. A floor past the view tells of
    /// history collected.
    ///
    /// # Errors
    ///
    /// [`StorageError::CutLost`].
    fn scope_view_intact(&self, cut: &crate::engine::fixed_cut::FixedCut) -> StorageResult<()> {
        use lsm_tree::AbstractTree as _;
        let partition = cut.scope.partition();
        if self.scope_repairs(&cut.scope)? != (false, cut.repairs)
            || self.tree(partition)?.oldest_retained_seqno() >= cut.bound
        {
            return Err(StorageError::CutLost { bound: cut.bound });
        }
        Ok(())
    }
}

impl Deployment {
    /// Refuse a cut whose view this store does not hold: one taken of a
    /// store closed since. Its bound may still be readable here, but nothing
    /// kept it, so serving it would hide that the view was lost.
    ///
    /// # Errors
    ///
    /// [`StorageError::CutLost`].
    pub fn held_cut(&self, cut: &crate::engine::fixed_cut::FixedCut) -> StorageResult<()> {
        if self.coordinator.holds(&cut._pin) {
            return Ok(());
        }
        Err(StorageError::CutLost { bound: cut.bound })
    }

    /// The units `entries` carry, entries of this store's own journal or of
    /// the consensus log it applies, read in log order: each unit with its
    /// own commit timestamp, whether `cut`'s view already holds it, and its
    /// data changes inside the cut's scope. A unit its operation binding
    /// refused carries no data changes.
    ///
    /// # Errors
    ///
    /// [`StorageError::CutLost`] for a cut this store does not hold;
    /// [`StorageError::InvalidConfig`] for a cut of another history;
    /// [`StorageError::CutUnsupported`] for an effect inside the scope the
    /// cut cannot carry; a frame or decision that cannot be read.
    pub fn cut_units_of(
        &self,
        cut: &crate::engine::fixed_cut::FixedCut,
        entries: &[crate::oplog::OplogEntry],
    ) -> StorageResult<Vec<crate::engine::fixed_cut::CutUnit>> {
        self.check_cut_history(cut)?;
        let mut units = Vec::new();
        for entry in entries {
            let payload = entry
                .encode()
                .map_err(|e| StorageError::Serialization(e.to_string()))?;
            let entry = crate::oplog::OplogEntryRef::decode(&payload)
                .map_err(|e| StorageError::Serialization(e.to_string()))?;
            let mut pool = crate::engine::fixed_cut::EntryPool::new(u64::MAX);
            self.units_of_entry(cut, &entry, &mut pool, &mut units)
                .map_err(|failed| match failed {
                    EntryOutcome::Failed(e) => e,
                    EntryOutcome::NoRoom | EntryOutcome::Unreadable => {
                        StorageError::Serialization(format!("entry {} cannot be read", entry.index))
                    }
                })?;
        }
        Ok(units)
    }

    /// Refuse a cut this store does not hold, or one of another history.
    fn check_cut_history(&self, cut: &crate::engine::fixed_cut::FixedCut) -> StorageResult<()> {
        self.held_cut(cut)?;
        if self.cut_history()? != Some(cut.history) {
            return Err(StorageError::InvalidConfig(
                "the cut was taken of another history".into(),
            ));
        }
        Ok(())
    }

    /// The units of one entry, read in place, appended to `units`: each
    /// unit decoded within what is left of `pool`, which its decoded form
    /// and the room the batch grows by are kept from.
    fn units_of_entry(
        &self,
        cut: &crate::engine::fixed_cut::FixedCut,
        entry: &crate::oplog::OplogEntryRef<'_>,
        pool: &mut crate::engine::fixed_cut::EntryPool,
        units: &mut Vec<crate::engine::fixed_cut::CutUnit>,
    ) -> Result<(), EntryOutcome> {
        use crate::oplog::OplogOpRef;
        let scope = &cut.scope;
        let unsupported = |what: &str| {
            EntryOutcome::Failed(StorageError::CutUnsupported {
                reason: format!("entry {} carries {what} inside the scope", entry.index),
            })
        };
        let mut sub = 0u32;
        // The namespace the raw ops after a marker are of.
        let mut raw_namespace = None;
        for op in &entry.ops {
            let frame = match op {
                OplogOpRef::Unit { frame } => *frame,
                // Names the namespace of the raw ops after it, which carry
                // none of their own.
                OplogOpRef::Namespace { id } => {
                    raw_namespace = Some(NamespaceId::from_raw(*id));
                    continue;
                }
                op => match raw_change_inside(scope, op, raw_namespace) {
                    Some(change) => return Err(unsupported(change)),
                    None => continue,
                },
            };
            let position = next_unit(entry.index, &mut sub)?;
            // A reader of rows: the unit's metadata commands and DERIVED work
            // are read to their ends and never built.
            let (unit, expanded) = decode_unit_rows(frame, pool)?;
            // A unit of another namespace holds nothing of the scope's.
            let named = namespace_named_by(&unit.mutations)
                .map_err(|SeveralNamespaces| unsupported(SeveralNamespaces::WHAT))?;
            if !scope.holds_namespace(named) {
                continue;
            }
            keep_decoded(&unit.mutations, expanded, pool)?;
            let commit_ts = unit.commit_ts.as_raw();
            // Any unit may have taken no effect: a bound one refused, or a
            // repeat of a proposal applied before.
            let refused = crate::engine::operations::unit_skipped(self, position)
                .map_err(EntryOutcome::Failed)?;
            let mut mutations = unit.mutations;
            if refused {
                mutations.clear();
            }
            // Numbered over the unit's whole projection, before the scope
            // chooses its rows.
            let events = events_inside(scope, position, &mutations, pool)?;
            keep_rows_inside(scope, &mut mutations, pool)?;
            grow_batch(units, pool)?;
            units.push(crate::engine::fixed_cut::CutUnit {
                position,
                commit_ts,
                mutations,
                refused,
                in_view: cut.in_view(position, commit_ts),
                events,
            });
        }
        Ok(())
    }

    /// Record the group whose log the member running over the engine
    /// applies, when its node opens.
    pub fn set_log_group(&self, group: coordinode_core::group::GroupId) {
        *self.log_group.write() = Some(group);
    }

    /// The history this store's log positions count entries of: its own
    /// journal's, named by its deployment, or its group's log. `None` while
    /// the deployment, or the group of a member, is not known.
    ///
    /// # Errors
    ///
    /// The deployment record cannot be read.
    pub fn cut_history(&self) -> StorageResult<Option<crate::engine::fixed_cut::CutHistory>> {
        use crate::engine::fixed_cut::CutHistory;
        let Some(deployment) = crate::engine::metadata::bound_deployment(self)? else {
            return Ok(None);
        };
        if self.oplog.is_some() {
            return Ok(Some(CutHistory::Journal(deployment)));
        }
        Ok((*self.log_group.read()).map(|group| {
            CutHistory::Group(coordinode_core::txn::read_concern::HistoryId { deployment, group })
        }))
    }

    /// [`Self::cut_history`] for a cut, which names its history.
    fn known_cut_history(&self) -> StorageResult<crate::engine::fixed_cut::CutHistory> {
        self.cut_history()?
            .ok_or_else(|| StorageError::CutNotReady {
                reason: "the history of the store's log is not known yet".into(),
            })
    }

    /// Keep the journal from `index` on for a rebuild from the latest local
    /// checkpoint ([`Self::checkpoint_replay_floor`]); `u64::MAX` when none
    /// needs it. Reclamation under a footprint limit never removes it.
    pub fn set_journal_keep_from(&self, index: u64) {
        self.journal_keep_from
            .store(index, std::sync::atomic::Ordering::Release);
    }

    /// Make room in the owned footprint: flush the memtables, which turns
    /// what they owe into tables, then remove the journal segments every tree
    /// then covers durably. What a rebuild from the latest checkpoint replays
    /// is kept, and so is every entry whose writes are not yet in a table.
    /// Covered segments go even inside the journal's retention window: the
    /// trees hold their effects, and the window is a time bound on history,
    /// not an obligation the limit may be broken for.
    ///
    /// One runs at a time; a call arriving while one runs waits for it and
    /// returns, its outcome being the room there is.
    pub fn reclaim_footprint(&self) {
        let Some(_one) = self.footprint_reclaim.try_lock() else {
            drop(self.footprint_reclaim.lock());
            return;
        };
        self.reclaim_counted();
    }

    /// One reclamation under the held lock; whether it failed.
    fn reclaim_counted(&self) -> bool {
        metrics::counter!("coordinode_footprint_reclamations_total").increment(1);
        match self.reclaim_journal() {
            Ok(()) => false,
            Err(e) => {
                tracing::warn!(error = %e, "footprint reclamation failed");
                true
            }
        }
    }

    /// Start reclaiming, in the background, the journal segments the trees
    /// cover as flushes land, rather than first when a write is refused for
    /// room. Only a store with its own journal and a hard limit has any; a
    /// consensus log keeps its own bounds. Runs until the returned handle
    /// drops.
    ///
    /// # Errors
    ///
    /// The thread cannot be spawned.
    pub fn start_journal_reclaim(
        self: &Arc<Self>,
    ) -> StorageResult<Option<crate::engine::journal_reclaim::JournalReclaimer>> {
        if self.oplog.is_none() || self.footprints.is_empty() {
            return Ok(None);
        }
        self.footprints
            .set_reclaim_wake(Arc::clone(&self.table_landed));
        crate::engine::journal_reclaim::JournalReclaimer::start(
            Arc::downgrade(self),
            Arc::clone(&self.table_landed),
        )
        .map(Some)
    }

    /// The reclaimer's wake, for a test that runs its rounds by hand.
    #[cfg(test)]
    pub(crate) fn table_landed(&self) -> Arc<coordinode_core::txn::wake::Wake> {
        Arc::clone(&self.table_landed)
    }

    /// One background reclamation, run only when it may remove something the
    /// last could not ([`crate::engine::journal_reclaim::Round::due`]). It
    /// takes its own turn after any reclamation running, and records what it
    /// read before it ran, so grounds that arrive meanwhile are not taken as
    /// checked. A round left with nothing new to do does not run again.
    pub(crate) fn journal_reclaim_round(
        &self,
        last: &mut Option<crate::engine::journal_reclaim::Round>,
    ) {
        use crate::engine::journal_reclaim::{Grounds, Round};
        let Some(oplog) = &self.oplog else {
            return;
        };
        let grounds = || {
            oplog.lock().ok().map(|log| Grounds {
                newest_sealed: log.newest_sealed(),
                floor: self
                    .journal_keep_from
                    .load(std::sync::atomic::Ordering::Acquire)
                    .min(self.consumer_journal_needs()),
                covered: self.coverage.as_ref().map_or(0, |c| c.applied_prefix()),
            })
        };
        let _one = self.footprint_reclaim.lock();
        let Some(checked) = grounds() else {
            return;
        };
        if checked.newest_sealed.is_none() || last.is_some_and(|round| !round.due(checked)) {
            return;
        }
        // Begun before the round: room coming back while it runs is seen if
        // it then fails, and its own failed output wakes nothing.
        let attempt = self.footprints.flush_attempt();
        let failed = self.reclaim_counted();
        if failed {
            attempt.failed();
        } else {
            // The segments it removed are room a stalled flush waits for,
            // which the attempt kept from counting as its own cleanup.
            drop(attempt);
            self.footprints.room_given_back();
        }
        *last = Some(Round { checked, failed });
    }

    fn reclaim_journal(&self) -> StorageResult<()> {
        let Some(oplog) = &self.oplog else {
            // A consensus member's log is held until its effects are in
            // tables: writing them out is what lets the log be truncated. A
            // store whose writes no log holds has nothing a flush releases
            // (its local journal holds only its own records), and a flush
            // would only take the room a compaction then needs.
            if self
                .flushes_release_journal
                .load(std::sync::atomic::Ordering::Acquire)
            {
                return self.persist();
            }
            return Ok(());
        };
        // Every entry below `covered` is in a table of every tree.
        let covered = self.persist_coverage_base()?;
        #[cfg(test)]
        if self
            .fail_journal_purge
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            return Err(StorageError::Io("injected journal purge failure".into()));
        }
        let mut log = oplog
            .lock()
            .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?;
        // What consumers need is read under the journal lock a hold is taken
        // under.
        let below = covered
            .min(
                self.journal_keep_from
                    .load(std::sync::atomic::Ordering::Acquire),
            )
            .min(self.consumer_journal_needs());
        // A segment is removed only once sealed: the active one is sealed when
        // all it holds is covered, and the next entry starts a new one.
        if log.next_index() <= below {
            log.rotate()?;
        }
        let removed = log.purge_before(below)?;
        tracing::debug!(removed, below, "footprint reclamation purged the journal");
        Ok(())
    }

    /// Record, durably, that this store's log is a consensus log of the store
    /// incarnation `incarnation`: from here on the store opens only as a
    /// member of its group, never with a journal of its own. Called before
    /// the log's first entry is written, and again to give a marker written
    /// before markers carried an incarnation its one; recording the same
    /// incarnation again does nothing.
    ///
    /// # Errors
    ///
    /// The engine was opened with a journal of its own, which a consensus
    /// log cannot share the store with; no endpoint can hold the log; the
    /// marker names another incarnation; the record cannot be written.
    pub fn bind_consensus_log(
        &self,
        incarnation: &crate::engine::promise::Incarnation,
    ) -> StorageResult<()> {
        if self.oplog.is_some() {
            return Err(StorageError::InvalidConfig(
                "a consensus log cannot start on a store opened with a journal of its own".into(),
            ));
        }
        match self.consensus_binding()? {
            ConsensusBinding::Bound(bound) if bound == *incarnation => {}
            ConsensusBinding::Bound(_) => {
                return Err(StorageError::InvalidConfig(
                    "the consensus log is bound to another store incarnation".into(),
                ));
            }
            ConsensusBinding::Unbound | ConsensusBinding::Unnamed => {
                crate::engine::promise::replace_file(
                    &*self.fs,
                    &self.select_oplog_endpoint(0)?.path,
                    CONSENSUS_LOG_MARKER,
                    crate::engine::promise::format_incarnation(incarnation).as_bytes(),
                    &self.footprints,
                )?;
            }
        }
        // From here on the consensus writes its records beside everything else
        // the store grows: its log, the member-local journal and the second
        // copy of its promise are all on this endpoint.
        let endpoint = self.select_oplog_endpoint(0)?;
        if let Some(footprint) = self.footprints.for_path(&endpoint.path) {
            footprint.keep_consensus_room();
        }
        // Bound, whether by this call or before it: the log's tables release it.
        self.flushes_release_journal
            .store(true, std::sync::atomic::Ordering::Release);
        // The caller has settled the member's records, and the open replaced
        // what else was lost with them: the bound is recorded now, so the
        // next open neither finds the loss again nor checks every copy again.
        match &self.local_journal {
            Some(local) if local.beginning_lost() => self.compact_local_journal(local),
            _ => Ok(()),
        }
    }

    /// Fold and flush every open tree of every namespace and drop what they
    /// then hold from the member-local journal: an entry goes only once each
    /// tree it reached covers it.
    fn compact_local_journal(
        &self,
        local: &crate::engine::local_journal::LocalJournal,
    ) -> StorageResult<()> {
        local.compact(
            || self.trees_with_closing(),
            || self.next_seqno(),
            |id, tree| self.write_out(id, tree),
        )
    }

    /// [`Self::compact_local_journal`] once enough entries have gathered,
    /// behind a record already written. A tree with no room for its tables
    /// puts it off and fails nothing: the journal keeps all it held. Only the
    /// error of a flush refused before its table was installed is taken so;
    /// any other stands.
    ///
    /// # Errors
    ///
    /// As [`crate::engine::local_journal::LocalJournal::compact`], but for
    /// that refusal.
    fn compact_due_local_journal(
        &self,
        local: &crate::engine::local_journal::LocalJournal,
    ) -> StorageResult<()> {
        let refused = core::cell::Cell::new(false);
        let compacted = local.compact(
            || self.trees_with_closing(),
            || self.next_seqno(),
            |id, tree| {
                self.write_out(id, tree).inspect_err(|e| {
                    refused.set(matches!(e, StorageError::CapacityExhausted { .. }));
                })
            },
        );
        match compacted {
            Err(e) if refused.get() => {
                tracing::warn!(error = %e, "the member-local journal is compacted later");
                local.put_off_compaction();
                Ok(())
            }
            compacted => compacted,
        }
    }

    /// Whether this store's log is bound to a consensus group, and the store
    /// incarnation the binding names.
    ///
    /// # Errors
    ///
    /// No endpoint can hold the log, or the marker cannot be read or names
    /// no incarnation.
    pub fn consensus_binding(&self) -> StorageResult<ConsensusBinding> {
        binding_at(&*self.fs, &self.select_oplog_endpoint(0)?.path)
    }

    /// Whether this member's own consensus records were found lost, with the
    /// beginning of the journal that kept them: what the Raft tree holds is
    /// then the rest of a history whose start is unknown, and proves a vote
    /// only together with the second copy. Until the settled records are bound
    /// ([`Self::bind_consensus_log`]).
    pub fn member_records_lost(&self) -> bool {
        self.local_journal
            .as_ref()
            .is_some_and(crate::engine::local_journal::LocalJournal::beginning_lost)
    }

    /// The second copy of this member's consensus promise, kept beside the
    /// consensus log out of reach of every tree repair.
    ///
    /// # Errors
    ///
    /// No endpoint can hold the log, or the file exists and cannot be read.
    pub fn read_promise_copy(&self) -> StorageResult<crate::engine::promise::PromiseCopy> {
        crate::engine::promise::read_copy(&*self.fs, &self.select_oplog_endpoint(0)?.path)
    }

    /// Write `payload`, for the store incarnation `incarnation`, as the
    /// newest record of the second copy of this member's consensus records:
    /// durable when this returns. Written even when the copy already reads
    /// the same: what an earlier process left may never have reached the
    /// disk.
    ///
    /// # Errors
    ///
    /// No endpoint can hold the log, the endpoint has no room for the file,
    /// or a write or sync fails. Nothing is promised then: the next write
    /// makes the copy durable again.
    pub fn write_promise_copy(
        &self,
        incarnation: &crate::engine::promise::Incarnation,
        payload: &[u8],
    ) -> StorageResult<()> {
        let mut writer = self.promise_copy.lock();
        crate::engine::promise::write_copy(
            &*self.fs,
            &self.select_oplog_endpoint(0)?.path,
            &mut writer,
            incarnation,
            payload,
            &self.footprints,
        )
    }

    /// Bring the second copy of the consensus records up to date with
    /// `current`, which reads them from where they are kept live: `current`
    /// runs under the same lock as every other write, so the copy never goes
    /// back to records older than what an earlier write left. Records this
    /// process already wrote durably are not written again; anything else,
    /// a copy that only reads the same included, is.
    ///
    /// # Errors
    ///
    /// The errors of `current`, or of writing the copy.
    pub fn refresh_promise_copy(
        &self,
        incarnation: &crate::engine::promise::Incarnation,
        current: impl FnOnce() -> StorageResult<Vec<u8>>,
    ) -> StorageResult<()> {
        let mut writer = self.promise_copy.lock();
        let payload = current()?;
        if writer.holds(incarnation, &payload) {
            return Ok(());
        }
        crate::engine::promise::write_copy(
            &*self.fs,
            &self.select_oplog_endpoint(0)?.path,
            &mut writer,
            incarnation,
            &payload,
            &self.footprints,
        )
    }

    /// Fold the journal's applied prefix into every tree that may hold an
    /// entry no table does, the ones no entry reached and those of a set
    /// being closed included, and persist them: every index below the
    /// returned bound is covered durably, so journal entries below it can go
    /// without leaving a hole a later open cannot account for. The trees of a
    /// closed namespace stay closed: what they hold is recorded
    /// ([`crate::engine::closed_sets`]), and the bound, recorded last, says
    /// nothing below it is missing from them. 0 on a store without a journal.
    ///
    /// # Errors
    ///
    /// The flush fails; the bound recorded before stands.
    pub(crate) fn persist_coverage_base(&self) -> StorageResult<u64> {
        let Some(coverage) = &self.coverage else {
            return Ok(0);
        };
        let mut folded = coverage.lock_folded();
        // Before the trees are listed: whatever holds an entry below it in
        // memory is open or closing then.
        let next = coverage.applied_prefix();
        let targets = self.journal_targets();
        // Above every marker below `next`: each of those entries drew its
        // commit_ts from this generator before it was applied.
        let at = self.next_seqno();
        let records = TreeId::system(Partition::Deployment);
        for (id, tree) in targets.trees.iter().filter(|(id, _)| *id != records) {
            let based = coverage.based(*id);
            if based < next {
                coverage::write_fold(tree, Domain::Journal, based, next, &[], at);
                coverage.note_based(*id, next);
            }
        }
        #[cfg(feature = "columnar")]
        for ((namespace, table_id), markers) in coverage.take_table_markers_below(next) {
            // A dropped table, or a dropped namespace, took its markers with
            // it.
            if let Some(tree) = targets
                .tables
                .get(&namespace)
                .and_then(|registry| registry.get(&table_id))
            {
                let markers = markers.into_iter().map(|index| (index, 0));
                coverage::write_table_fold(&tree, Domain::Journal, next, &[], markers, at);
            }
        }
        self.coordinator.flush_trigger().wrote_unmeasured();
        for (id, tree) in targets.trees.iter().filter(|(id, _)| *id != records) {
            self.persist_memtables_in_order(Some(*id), tree, true)?;
        }
        #[cfg(feature = "columnar")]
        for registry in targets.tables.values() {
            self.flush_tables(registry)?;
        }
        // Every device: the records below say what these tables hold, and
        // may lie on another one.
        self.sync_endpoint_devices()?;
        self.record_purge_bound(coverage, next, &targets)?;
        folded.set_folded(next);
        Ok(next)
    }

    /// Record, durably, that every entry below `next` is in the tables of
    /// every tree it wrote to. The records of the namespaces `targets` lists
    /// end: their trees now carry `next` themselves, and what the records say
    /// of an earlier close would pass for them no longer. What is left for
    /// one with columnar tables is what each of those holds. None of the
    /// namespaces has closed since: a close records what it holds under the
    /// fold lock, which the caller holds.
    fn record_purge_bound(
        &self,
        coverage: &Coverage,
        next: u64,
        targets: &namespace_gates::JournalTargets,
    ) -> StorageResult<()> {
        let id = TreeId::system(Partition::Deployment);
        let records = self.system_tree(Partition::Deployment)?;
        // Ahead of the bound: a crash between the two leaves a record out,
        // never one the new bound would be read with.
        for namespace in targets.namespaces() {
            let key = closed_sets::key(namespace);
            let recorded = records.get(key, lsm_tree::SeqNo::MAX)?;
            #[cfg(feature = "columnar")]
            let held = self.tables_held(targets, namespace, next)?;
            // Tables this build does not open hold what they held.
            #[cfg(not(feature = "columnar"))]
            let held = match recorded.as_deref() {
                Some(recorded) => closed_sets::HeldSet::decode(recorded)?.tables_alone()?,
                None => None,
            };
            match held {
                Some(held) if recorded.as_deref() != Some(held.as_slice()) => {
                    // A set being closed may be a dropped namespace's.
                    if namespace_open::live_at(records, namespace, lsm_tree::SeqNo::MAX)? {
                        records.insert(key, held, self.next_seqno());
                    }
                }
                None if recorded.is_some() => {
                    records.remove(key, self.next_seqno());
                }
                _ => {}
            }
        }
        let based = coverage.based(id);
        if based < next || coverage.purged_below() < next {
            let at = self.next_seqno();
            let payload = next.to_be_bytes();
            coverage::write_fold(records, Domain::Journal, based, next, &payload, at);
            coverage.note_based(id, next);
        }
        self.coordinator.flush_trigger().wrote_unmeasured();
        self.write_out(id, records)?;
        coverage.set_purged_below(next);
        Ok(())
    }

    /// The record of what the columnar tables of `namespace`, one `targets`
    /// lists, hold below `next`, all of it written to table files by now;
    /// `None` for a namespace without tables.
    #[cfg(feature = "columnar")]
    fn tables_held(
        &self,
        targets: &namespace_gates::JournalTargets,
        namespace: NamespaceId,
        next: u64,
    ) -> StorageResult<Option<Vec<u8>>> {
        if let Some(registry) = targets.tables.get(&namespace) {
            let table_ids = registry.table_ids();
            if !table_ids.is_empty() {
                let mut held = closed_sets::HeldSet::of_open_tables();
                for table_id in table_ids {
                    if let Some(tree) = registry.get(&table_id) {
                        let table = TreeCoverage::read(&tree, Domain::Journal)?;
                        held.add_table(table_id, &table, next);
                    }
                }
                return held.encode().map(Some);
            }
        }
        Ok(None)
    }

    /// Resolve the oplog target endpoint for a given shard (the
    /// endpoint-to-journal placement rule). Convenience accessor that re-runs the per-shard
    /// round-robin selection logic from [`crate::engine::config::StorageConfig::select_oplog_endpoint`]
    /// against the stored endpoint list. Returns an `Io` error if no
    /// endpoint qualifies — typical caller is `LogStore::open` (Raft),
    /// which surfaces this as a configuration error.
    pub fn select_oplog_endpoint(
        &self,
        shard_id: u32,
    ) -> StorageResult<&crate::engine::config::EndpointConfig> {
        let eligible: Vec<&crate::engine::config::EndpointConfig> = self
            .endpoints
            .iter()
            .filter(|ep| ep.is_oplog_eligible())
            .collect();
        if eligible.is_empty() {
            return Err(StorageError::Io(
                "no oplog-eligible endpoint configured (need Durable or Degraded \
                 durability: the oplog must survive a process restart)"
                    .to_string(),
            ));
        }
        // SAFETY: eligible non-empty checked above.
        Ok(eligible[(shard_id as usize) % eligible.len()])
    }

    /// All oplog-eligible endpoints — used for cross-endpoint recovery scan.
    /// On engine open, callers (`LogStore::open` for Raft) inspect every
    /// oplog-eligible endpoint's `oplog/<shard_id>/` directory to
    /// discover sealed segments that may have been written under a
    /// previous config-driven endpoint routing.
    pub fn all_oplog_eligible_endpoints(&self) -> Vec<&crate::engine::config::EndpointConfig> {
        self.endpoints
            .iter()
            .filter(|ep| ep.is_oplog_eligible())
            .collect()
    }

    /// Advance the seqno by one and return the new value.
    ///
    /// Used by [`WriteBatch`] to assign a single seqno to an entire batch.
    pub(crate) fn next_seqno(&self) -> lsm_tree::SeqNo {
        self.coordinator.next_seqno()
    }

    /// Update the GC watermark for the seqno-based retention filter.
    ///
    /// Versions with `seqno <= watermark` become eligible for removal
    /// during LSM compaction.
    pub fn set_gc_watermark(&self, watermark: u64) {
        self.coordinator.set_gc_watermark(watermark);
    }

    /// Pin a read snapshot at the current seqno, holding the GC watermark at or
    /// below it until the returned guard drops. A reader that holds the guard
    /// for the lifetime of its snapshot reads is guaranteed that compaction
    /// will not fold or collect any state it must still observe. Returns the
    /// pinned seqno to read at.
    pub fn pin_snapshot(&self) -> (lsm_tree::SeqNo, SnapshotPin) {
        self.coordinator.pin_snapshot()
    }

    /// Pin a read snapshot at an explicit seqno (a time-travel statement, a
    /// long-lived backup / CDC consumer). Holds the GC watermark at or below
    /// `seqno` until the guard drops. `None` when `seqno` is already below the
    /// watermark: that history may be collected and no pin can protect it;
    /// read at or above [`Self::gc_watermark`] instead.
    pub fn pin_snapshot_at(&self, seqno: lsm_tree::SeqNo) -> Option<SnapshotPin> {
        self.coordinator.pin_snapshot_at(seqno)
    }

    /// Pin a snapshot at `seqno` only if this store still serves reads there,
    /// or the oldest seqno it does serve.
    ///
    /// The watermark alone is not that bound: a partition cleared, or the
    /// tables a range tombstone spans dropped, stops serving below its own
    /// floor whatever the watermark says (see [`Self::oldest_readable_seqno`]).
    /// The floors are checked under the pin: from then on no collection can
    /// raise one past `seqno`, so a pin granted here protects history that is
    /// there.
    pub fn pin_readable_snapshot_at(
        &self,
        seqno: lsm_tree::SeqNo,
    ) -> Result<SnapshotPin, lsm_tree::SeqNo> {
        let Some(pin) = self.coordinator.pin_snapshot_at(seqno) else {
            return Err(self.oldest_readable_seqno());
        };
        let horizon = self.oldest_readable_seqno();
        if seqno < horizon {
            return Err(horizon);
        }
        Ok(pin)
    }

    /// The latest complete snapshot, already pinned.
    #[cfg_attr(feature = "stage-timing", track_caller)]
    pub fn pin_latest_snapshot(&self) -> (lsm_tree::SeqNo, Option<SnapshotPin>) {
        #[cfg(feature = "stage-timing")]
        let (caller, start) = (std::panic::Location::caller(), std::time::Instant::now());
        let pinned = self.pin_new_snapshot(|| self.snapshot());
        #[cfg(feature = "stage-timing")]
        crate::stage_timing::record_from("snapshot.pin_latest", caller, start);
        pinned
    }

    /// The cut an offline capture of the whole store reads every partition
    /// at (strictly below it), pinned for as long as the capture reads.
    ///
    /// A store outside any group learns of every commit before it lands, so
    /// its latest complete snapshot is such a cut. A store holding a group's
    /// history applied commits in log order, which need not be timestamp
    /// order: its cut is the log's closed bound as its Schema tree records
    /// it, below which every commit is in an entry applied before. That
    /// bound only holds where every partition physically holds every entry
    /// it accounts for, which the trees' coverage bases must show; a power
    /// cut that kept the bound and lost an entry behind it in another tree
    /// is refused, not captured as if the bound held. Every included tree,
    /// the consumer registry among them although it keeps no history of its
    /// own, must still serve the cut under the pin, or the capture is
    /// refused rather than read a later state.
    ///
    /// # Errors
    ///
    /// [`StorageError::CaptureRefused`] when no cut qualifies; a read of the
    /// closed bound or of a coverage record fails.
    pub fn pin_capture_cut(&self) -> StorageResult<(lsm_tree::SeqNo, Option<SnapshotPin>)> {
        use lsm_tree::AbstractTree as _;
        let refuse = |reason: String| StorageError::CaptureRefused { reason };
        let (cut, pin) = if self.group_history {
            let ledger = self.stored_closure_ledger()?;
            let coverage = self.raft_coverage()?;
            // Every tree of every namespace but the node-local consensus one.
            let mut included: Vec<TreeId> = coverage
                .trees()
                .filter(|id| id.part != Partition::Raft)
                .collect();
            included.sort();
            for id in included {
                match coverage.base_of(id) {
                    Some(next) if next > ledger.last_index() => {}
                    held => {
                        return Err(refuse(format!(
                            "its closed bound accounts for its group's log through entry {}, \
                             but its {id} tree is shown to hold that log only below {}; open \
                             it as a member until its trees hold the entries, then capture",
                            ledger.last_index(),
                            held.unwrap_or(0)
                        )));
                    }
                }
            }
            #[cfg(feature = "columnar")]
            if !self.coordinator.sets().table_trees().is_empty() {
                return Err(refuse(
                    "rows of its STORAGE COLUMNAR tables installed from a snapshot carry this \
                     member's own timestamps, so no closed cut of them can be shown complete"
                        .into(),
                ));
            }
            let cut = self.snapshot().min(ledger.below());
            if cut == 0 {
                return Err(refuse(
                    "no commit of its group's log is known closed".into(),
                ));
            }
            let pin = self.pin_readable_snapshot_at(cut).map_err(|horizon| {
                refuse(format!(
                    "its closed cut {cut} is below the oldest state it still serves, {horizon}"
                ))
            })?;
            (cut, Some(pin))
        } else {
            self.pin_latest_snapshot()
        };
        // Under the pin, no collection raises a floor past the cut any more.
        for (id, tree) in self.coordinator.trees() {
            if id.part == Partition::Raft {
                continue;
            }
            let floor = tree.oldest_retained_seqno();
            if cut <= floor {
                return Err(refuse(format!(
                    "its {id} tree no longer holds its state at the cut {cut} (collected \
                     through {floor})"
                )));
            }
        }
        Ok((cut, pin))
    }

    /// [`Self::pin_latest_snapshot`] for a read that must not see a write a
    /// crash can still take back: the latest complete snapshot, lowered to
    /// [`Self::durable_view`].
    #[cfg_attr(feature = "stage-timing", track_caller)]
    pub fn pin_durable_snapshot(&self) -> (lsm_tree::SeqNo, Option<SnapshotPin>) {
        #[cfg(feature = "stage-timing")]
        let (caller, start) = (std::panic::Location::caller(), std::time::Instant::now());
        let pinned = self.pin_new_snapshot(|| self.durable_view(self.snapshot()));
        #[cfg(feature = "stage-timing")]
        crate::stage_timing::record_from("snapshot.pin_durable", caller, start);
        pinned
    }

    /// Hold the set of trees for an operation that changes them outside one
    /// commit, until the returned hold drops: a capture or repair waits for
    /// it (see [`crate::engine::tree_set`]). Waits while one has the set.
    pub fn hold_tree_set(&self) -> crate::engine::tree_set::TreeSetHold {
        self.tree_set.hold()
    }

    /// The gate over the set of trees.
    pub(crate) fn tree_set_gate(&self) -> &crate::engine::tree_set::TreeSetGate {
        &self.tree_set
    }

    /// Name the catalog's list of tables: from here on a capture of a store
    /// no Raft log orders is refused while the catalog and the table trees
    /// disagree ([`StorageError::CatalogMismatch`]).
    pub fn set_catalog_inventory(
        &self,
        inventory: Arc<dyn crate::engine::tree_set::CatalogInventory>,
    ) {
        *self.catalog.lock() = Some(inventory);
    }

    /// The catalog's list of tables, if one is named.
    pub(crate) fn catalog_inventory(
        &self,
    ) -> Option<Arc<dyn crate::engine::tree_set::CatalogInventory>> {
        self.catalog.lock().clone()
    }

    /// Shared holds of the set of trees granted so far, for tests that count
    /// them.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn tree_set_holds_granted(&self) -> u64 {
        self.tree_set.holds_granted()
    }

    /// Operations a capture or repair keeps waiting for the set of trees now,
    /// for tests that need one to have met it.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn tree_set_holds_kept_waiting(&self) -> usize {
        self.tree_set.holds_kept_waiting()
    }

    /// Tell `told` each time a capture or repair finds the set of trees held
    /// and has to wait for it, for tests that need the two to overlap.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn tell_on_tree_set_wait(&self, told: std::sync::mpsc::Sender<()>) {
        self.tree_set.tell_on_wait(told);
    }

    /// The write concern for a commit no answer depends on (field-dictionary
    /// registration, index-build pages and bookkeeping). On a store with its
    /// own journal it is logged and applied like any commit and left to the
    /// next sync: an answer that promises durability, a table flush or the
    /// journal's flusher covers it, and a crash before that loses only what
    /// recovery redoes (the log keeps it ahead of every entry that relies on
    /// it). A group keeps majority: consensus syncs its log by itself.
    pub fn bookkeeping_concern(&self) -> WriteConcern {
        if self.oplog.is_some() {
            WriteConcern {
                w: coordinode_core::txn::write_concern::WriteAck::LEADER,
                journal: Journal::Cache,
                timeout_ms: 0,
            }
        } else {
            WriteConcern::majority()
        }
    }

    /// Memtables this store has written to tables on demand since it opened
    /// (persist, partition persist, checkpoint, close); background flushes
    /// by size are not counted. For observing what a workload costs.
    pub fn memtable_flushes(&self) -> u64 {
        self.memtable_flushes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Device flushes this store's journal has completed since it opened:
    /// its own journal, or the member-local one when its log is a consensus
    /// log; `None` for a store kept in memory. For observing what a workload
    /// costs in syncs.
    pub fn journal_syncs(&self) -> Option<u64> {
        let guard = self.journal_in_use()?.lock().ok()?;
        Some(guard.deferred().syncs())
    }

    /// The highest snapshot at or below `view` that holds only durable
    /// effects: below every commit still in flight and below every journal
    /// entry not yet synced. A read that must not see a write a crash can
    /// still take back (`majority`, `snapshot`, `linearizable`) reads here;
    /// `local` reads `view`. Chosen from what memory already holds: no sync,
    /// no wait. A store whose log is a consensus log applies only what is
    /// durable, so for it the answer is `view`.
    pub fn durable_view(&self, view: lsm_tree::SeqNo) -> lsm_tree::SeqNo {
        if self.oplog.is_none() {
            return view;
        }
        self.pending_commits.durable_floor(view)
    }

    /// [`Self::durable_view`] for a view of `scope`: a commit in flight
    /// confined to another namespace does not hold it back; the journal's
    /// unsynced tail does, whoever's it is.
    pub fn durable_view_in(
        &self,
        scope: crate::engine::pending::ViewScope,
        view: lsm_tree::SeqNo,
    ) -> lsm_tree::SeqNo {
        if self.oplog.is_none() {
            return view;
        }
        self.pending_commits.durable_floor_in(scope, view)
    }

    /// Choose a snapshot that is not behind the present and pin it in the same
    /// step: the latest complete snapshot, or a timestamp freshly allocated
    /// from the clock.
    ///
    /// Choosing and then calling [`Self::pin_snapshot_at`] is two steps, and
    /// commits can land between them: the snapshot floor rises past the
    /// choice, the next pin released anywhere publishes it as the watermark,
    /// and the pin is refused. So the watermark is held where it stands first.
    /// The watermark never exceeds the snapshot floor, the floor only rises,
    /// and a fresh timestamp is above it, so the choice made under the hold is
    /// at or above the held watermark and pinning it cannot be refused.
    ///
    /// `choose` must not return a seqno older than the moment it is called;
    /// a historical snapshot is pinned with [`Self::pin_snapshot_at`], which
    /// refuses it when its history may be gone.
    pub fn pin_new_snapshot(
        &self,
        choose: impl FnOnce() -> lsm_tree::SeqNo,
    ) -> (lsm_tree::SeqNo, Option<SnapshotPin>) {
        let hold = self.coordinator.hold_watermark();
        let snapshot = choose();
        self.pin_chosen(hold, snapshot)
    }

    /// Pin a view nothing can land under while it is read, chosen and pinned
    /// in one step: the latest at or below the clock's value, below every
    /// commit in flight here that a view of `scope` can see and, on a member
    /// applying a group's log, under what that log brings nothing more to
    /// ([`PendingCommits::whole_view_in`](crate::engine::pending::PendingCommits::whole_view_in)).
    /// Neither proof rests on who leads by the time the view is read: both
    /// hold across a change of leadership. A `durable` view stays, besides,
    /// below every journal entry not yet synced.
    ///
    /// `None` on a member with no settled view: nothing there proves any
    /// state whole, and the caller waits for one or refuses.
    pub fn pin_whole_view(
        &self,
        scope: crate::engine::pending::ViewScope,
        durable: bool,
        read_clock: impl FnOnce() -> lsm_tree::SeqNo,
    ) -> Option<(lsm_tree::SeqNo, Option<SnapshotPin>)> {
        let hold = self.coordinator.hold_watermark();
        // Read under the hold. The watermark held stands at or below the
        // collection floor it was computed with, and a bound is published as
        // the settled view before it becomes that floor, so the view read
        // here is at or above it and its pin is granted.
        let member = self.raft_fence().is_some();
        let mut view = self
            .pending_commits
            .whole_view_in(scope, member, read_clock)?;
        if durable {
            // Read after the commits in flight: one that left them lowered
            // the ceiling first.
            view = view.min(self.pending_commits.durable_ceiling());
        }
        Some(self.pin_chosen(hold, view))
    }

    /// Pin `snapshot`, chosen under `hold`, and let the hold go.
    fn pin_chosen(
        &self,
        hold: crate::engine::coordinator::WatermarkHold,
        snapshot: lsm_tree::SeqNo,
    ) -> (lsm_tree::SeqNo, Option<SnapshotPin>) {
        let pin = self.coordinator.pin_snapshot_at(snapshot);
        debug_assert!(
            pin.is_some(),
            "a snapshot chosen under a watermark hold was refused its pin"
        );
        drop(hold);
        #[cfg(any(test, feature = "test-faults"))]
        {
            let hook = self.on_snapshot_pinned.lock().take();
            if let Some(mut hook) = hook {
                hook();
            }
        }
        (snapshot, pin)
    }

    /// The oldest seqno a time-travel read can still be served at.
    ///
    /// Two boundaries, and the horizon is the later of them:
    ///
    /// - **Policy** — the GC watermark, which the configured time-travel
    ///   window, the consumer floor and live snapshot pins drive together.
    /// - **Physical** — each partition tree's persisted retention floor. A
    ///   compaction that collected below watermark `w` records `w - 1`; a
    ///   `clear` records its own install seqno, and dropping the tables a
    ///   range tombstone spans records up to its seqno, which prunes
    ///   history independently of the window, so this can sit above the
    ///   watermark. A read at or below the floor is refused by the tree itself
    ///   (`lsm_tree::Error::SnapshotBelowRetention`), hence the `+ 1`.
    ///
    /// The system partitions keep no history of their own (see
    /// [`Partition::is_system`]), so their floors run ahead of the window and
    /// do not bound a time-travel read of data.
    pub fn oldest_readable_seqno(&self) -> lsm_tree::SeqNo {
        let mut horizon = self.coordinator.gc_watermark_value();
        for (id, tree) in self.coordinator.trees() {
            if !id.part.is_system() {
                horizon = horizon.max(first_readable_in(&tree));
            }
        }
        horizon
    }
}

/// What one scan of `tree` holds, as a fixed part and a part per byte of its
/// longest record: [`StorageEngine::scan_hold_bytes`] is their sum.
fn scan_hold_terms(tree: &lsm_tree::AnyTree) -> (u64, u64) {
    use lsm_tree::AbstractTree as _;
    // The read's own state and memtable iterators.
    const READS_FIXED: u64 = 16 << 10;
    // The trees' data block size: the LSM default, which the engine keeps.
    const DATA_BLOCK: u64 = 4096;
    // A table read's iterator beside the block it stands in.
    const TABLE_READ: u64 = 1024 + DATA_BLOCK;
    // A range read opens a run's first table as a source of its own and the
    // rest as a second, one table at a time.
    const READS_PER_RUN: u64 = 2;
    // Each of the first level's runs and the one of each deeper level; the
    // memtables count as one more.
    let runs: u64 = tree
        .current_version()
        .iter_levels()
        .map(|level| level.run_count() as u64)
        .sum::<u64>()
        + 1;
    // A data block holds at most one record past its size.
    (
        READS_FIXED + READS_PER_RUN * runs * TABLE_READ,
        READS_PER_RUN * runs,
    )
}

/// The first seqno `tree` still serves: one past its persisted retention
/// floor.
fn first_readable_in(tree: &lsm_tree::AnyTree) -> lsm_tree::SeqNo {
    use lsm_tree::AbstractTree as _;
    // A tree serves strictly above its floor, so the first readable seqno is
    // one past it. Plain arithmetic: the floor is a watermark or an install
    // seqno, both from the seqno generator (HLC microseconds or a counter),
    // and is never `SeqNo::MAX`, the read-latest sentinel a caller passes to
    // a read. The `debug_assert` fails loudly if that ever stops holding,
    // which is where it would need fixing.
    let oldest_retained = tree.oldest_retained_seqno();
    debug_assert!(
        oldest_retained < lsm_tree::SeqNo::MAX,
        "retention floor at the read-latest sentinel"
    );
    oldest_retained + 1
}

impl StorageEngine {
    /// Refuse a snapshot read of `part` below the retention horizon: the GC
    /// watermark, or `part`'s own retention floor where it is higher. Version
    /// history there may already be collected; answering from what survived
    /// would return a wrong (newer or missing) version, and once the history
    /// is pruned the tree has no retained version to serve it from at all.
    ///
    /// Only the tree read takes part: another partition's floor says nothing
    /// about this one's history, and reading every tree's floor on each read
    /// takes each tree's version lock for nothing. The check stands before
    /// the read because a key whose index installation is gone is answered
    /// "absent" without reaching the tree, and that answer must hold at the
    /// snapshot too. The tree checks its own floor again as it reads, which
    /// covers a floor that rises in between. A system partition keeps no
    /// history of its own (see [`Partition::is_system`]), so only the
    /// watermark bounds a read of it, as for [`Self::oldest_readable_seqno`].
    fn check_snapshot_retained(
        &self,
        part: Partition,
        snapshot: lsm_tree::SeqNo,
    ) -> StorageResult<()> {
        let mut watermark = self.coordinator.gc_watermark_value();
        if !part.is_system()
            && let Ok(tree) = self.tree(part)
        {
            watermark = watermark.max(first_readable_in(tree));
        }
        if snapshot < watermark {
            return Err(StorageError::SnapshotOutsideRetention {
                snapshot,
                watermark,
            });
        }
        Ok(())
    }
}

impl Deployment {
    /// Advance the GC watermark toward the current seqno when no read snapshot
    /// is pinned. Lets compaction fold merge operands and collect old versions
    /// during quiescent periods; a no-op while any snapshot is pinned.
    pub fn advance_gc_watermark(&self) {
        self.coordinator.advance_gc_watermark();
    }

    /// Publish the consumer-registry retention floor (the seqno-space feed):
    /// `min(consumer_checkpoints, MVCC time-travel window)`, supplied by the
    /// `SeqnoConsumerRegistry` in `coordinode-replicate`. The effective GC
    /// watermark becomes `min(live snapshot pin / current seqno, floor)` — a
    /// lagging CDC / backup consumer or the retention window holds old MVCC
    /// versions back (CockroachDB protected-timestamp / TiDB service-safe-point
    /// shape) without ever overriding a live reader's pin. `u64::MAX` clears it.
    pub fn set_consumer_retention_floor(&self, floor: u64) {
        self.coordinator.set_consumer_retention_floor(floor);
        self.protections_pending
            .store(false, std::sync::atomic::Ordering::Release);
    }

    /// Whether this store opened over consumer registrations whose floors no
    /// registry has published yet: collection, of MVCC history and of the
    /// journal, is held until one does.
    pub fn consumer_protections_pending(&self) -> bool {
        self.protections_pending
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// The current GC watermark value: the seqno below which a time-travel
    /// read may already find its versions collected. `AS OF TIMESTAMP T` is
    /// exact for every `T >= watermark` (the version current at the watermark
    /// survives compaction as the base) and refused below it.
    pub fn gc_watermark(&self) -> u64 {
        self.coordinator.gc_watermark_value()
    }

    /// Set the MVCC time-travel retention window at runtime and republish the
    /// GC watermark. Takes effect for the next compaction; widening the window
    /// cannot bring back versions an earlier compaction already collected.
    /// Inert on an engine opened without an oracle (seqnos are not a clock).
    pub fn set_retention_window(&self, window: std::time::Duration) {
        self.coordinator
            .set_retention_window_us(retention_window_to_us(window));
    }

    /// The configured MVCC time-travel retention window.
    pub fn retention_window(&self) -> std::time::Duration {
        std::time::Duration::from_micros(self.coordinator.retention_window_us())
    }

    /// Capacity tracker handle — exposed so background scanners,
    /// Prometheus exporters, and admin RPCs can read per-endpoint
    /// usage state without going through `put`/`get` paths.
    pub fn capacity(&self) -> &Arc<crate::engine::capacity::CapacityTracker> {
        &self.capacity
    }

    /// Test hook: hold the flush monitor between passes until the guard
    /// drops, so no memtable is sealed or queued for a flush meanwhile.
    /// `None` once the engine stopped its flush manager.
    #[cfg(test)]
    pub(crate) fn hold_flush_monitor(&self) -> Option<crate::engine::flush::MonitorHoldGuard> {
        self.flush_manager.as_ref().map(FlushManager::hold_monitor)
    }

    /// Refresh the capacity report from the owned footprints (an endpoint
    /// without a hard limit by walking its folder). Side effects:
    /// severity-transition logs and gauges, and (when the endpoint strategy
    /// is `CascadeEvict`) a cascade-eviction fire at the 95% emergency
    /// threshold. Enforcement is the footprint's, not this report's.
    ///
    /// Synchronous — caller decides cadence. A background polling
    /// loop wrapper lives in the engine's open path.
    pub fn refresh_capacity(&self) {
        run_capacity_refresh(
            &self.capacity,
            &self.endpoints,
            &self.coordinator.trees(),
            &self.footprints,
            |id| self.cascade_evict_endpoint(id),
        );
    }

    /// The value of `key` in the system set's `part` now.
    ///
    /// # Errors
    ///
    /// `part` has no tree in the system set, or the read fails.
    pub fn system_get(&self, part: Partition, key: &[u8]) -> StorageResult<Option<bytes::Bytes>> {
        let value = self.read_system_now(part, |tree, now| match tree.get(key, now) {
            Err(lsm_tree::Error::SnapshotBelowRetention { .. }) => Ok(None),
            read => Ok(Some(read?)),
        })?;
        Ok(crate::engine::revision::user_bytes(part, key, value)?)
    }

    /// Read the system set's `part` as it is now with `read`, which answers
    /// `None` when the tree no longer serves the moment it was given: the
    /// tree was replaced after the moment was taken, and is read again at a
    /// later one.
    fn read_system_now<T>(
        &self,
        part: Partition,
        read: impl Fn(&lsm_tree::AnyTree, lsm_tree::SeqNo) -> StorageResult<Option<T>>,
    ) -> StorageResult<T> {
        self.read_system_from(part, self.coordinator.current_seqno(), read)
    }

    /// [`Self::read_system_now`], the moment first tried being `now`.
    fn read_system_from<T>(
        &self,
        part: Partition,
        mut now: lsm_tree::SeqNo,
        read: impl Fn(&lsm_tree::AnyTree, lsm_tree::SeqNo) -> StorageResult<Option<T>>,
    ) -> StorageResult<T> {
        let tree = self.system_tree(part)?;
        loop {
            if let Some(read) = read(tree, now)? {
                return Ok(read);
            }
            // A replacement takes its own moment before it is seen.
            let later = self.coordinator.current_seqno();
            if later <= now {
                return Err(StorageError::SnapshotOutsideRetention {
                    snapshot: now,
                    watermark: first_readable_in(tree),
                });
            }
            now = later;
        }
    }

    /// The records of the system set's `part` under `prefix` now. The view
    /// is the iterator's from its creation on: a later replacement of the
    /// tree does not show in it.
    fn scan_system_now(&self, part: Partition, prefix: &[u8]) -> StorageResult<StorageIter> {
        self.read_system_now(part, |tree, now| {
            let rows = coverage::user_prefix(part, tree, prefix, now);
            // After the view is taken: one refused holds only the refusal.
            let served = now == 0 || tree.retention_floor() < now;
            Ok(served.then_some(rows))
        })
    }

    /// Write `key` of the system set's `part` directly, at the next seqno,
    /// admitted on the owned footprint like any direct write.
    ///
    /// # Errors
    ///
    /// `part` has no tree in the system set, the write is not admitted, or
    /// the tree refuses it.
    pub fn system_put(&self, part: Partition, key: &[u8], value: &[u8]) -> StorageResult<()> {
        self.system_write(part, key, (key.len() + value.len()) as u64, |seqno| {
            let mut batch = lsm_tree::WriteBatch::with_capacity(1);
            batch.insert(
                key,
                crate::engine::revision::stored(part, key, value, seqno)?,
            );
            Ok(batch)
        })
    }

    /// Delete `key` of the system set's `part` directly, as
    /// [`Self::system_put`] writes.
    ///
    /// # Errors
    ///
    /// As [`Self::system_put`].
    pub fn system_delete(&self, part: Partition, key: &[u8]) -> StorageResult<()> {
        self.system_write(part, key, key.len() as u64, |_| {
            let mut batch = lsm_tree::WriteBatch::with_capacity(1);
            batch.remove(key);
            Ok(batch)
        })
    }

    /// Apply the batch `build` makes for the seqno the write lands at, one
    /// direct write of `key` carrying `bytes`, to the system set's `part`.
    fn system_write(
        &self,
        part: Partition,
        key: &[u8],
        bytes: u64,
        build: impl FnOnce(lsm_tree::SeqNo) -> StorageResult<lsm_tree::WriteBatch>,
    ) -> StorageResult<()> {
        let tree = self.system_tree(part)?;
        let _admitted =
            self.admit_partition_write([part], crate::engine::footprint::footprint_of(bytes, 1))?;
        // Held until the data is in: no complete snapshot may cover its seqno
        // before.
        let (seqno, _landing) = self.pending_commits.admit_direct(|| self.next_seqno());
        let (added, memtable) = tree.apply_batch(build(seqno)?, seqno)?;
        self.coordinator
            .flush_trigger()
            .wrote(tree, part, added, memtable);
        self.write_taps.wrote(TreeId::system(part), [key]);
        if let Some(cache) = &self.tiered_cache {
            cache.remove(TreeId::system(part), key);
        }
        Ok(())
    }

    /// The store bound to its one namespace: what a store of one namespace
    /// reads and writes through. A fresh store, one whose catalog never
    /// held a namespace, is initialized as its own: it creates the one
    /// namespace [`DEFAULT_NAMESPACE`](coordinode_core::namespace::DEFAULT_NAMESPACE).
    /// One whose namespaces were all dropped is not: its own namespace is
    /// never created again behind its catalog.
    ///
    /// # Errors
    ///
    /// [`StorageError::NoNamespace`] for a store whose namespaces were all
    /// dropped; [`StorageError::SeveralNamespaces`] for one holding several;
    /// the creation's errors.
    pub fn single_store(&self) -> StorageResult<StorageEngine> {
        let live: Vec<(NamespaceId, coordinode_core::namespace::NamespaceRecord)> =
            crate::engine::metadata::namespaces(self)?
                .into_iter()
                .filter(|(_, record)| {
                    record.state == coordinode_core::namespace::NamespaceState::Live
                })
                .collect();
        match live.as_slice() {
            [(id, _)] => self.engine(*id),
            [] if crate::engine::metadata::namespace_allocator(self)? == 1 => {
                let id = self.create_namespace(coordinode_core::namespace::DEFAULT_NAMESPACE)?;
                self.engine(id)
            }
            [] => Err(StorageError::NoNamespace {
                path: self.data_dir.display().to_string(),
            }),
            many => Err(StorageError::SeveralNamespaces {
                path: self.data_dir.display().to_string(),
                names: many.iter().map(|(_, record)| record.name.clone()).collect(),
            }),
        }
    }

    /// This store bound to its anchor namespace ([`Self::anchor_namespace`])
    /// when the catalog holds one, else as [`Self::single_store`] makes a
    /// store's first: what a host serving the namespaces of its own store
    /// opens, the others reached by name.
    ///
    /// # Errors
    ///
    /// As [`Self::single_store`]; the anchor's trees cannot be opened.
    pub fn anchored_store(&self) -> StorageResult<StorageEngine> {
        if self.live_namespaces()?.is_empty() {
            return self.single_store();
        }
        self.engine(self.anchor_namespace()?)
    }

    /// The catalog's one live namespace.
    ///
    /// # Errors
    ///
    /// [`StorageError::NoNamespace`] when the catalog holds none,
    /// [`StorageError::SeveralNamespaces`] when it holds more than one, or the
    /// catalog cannot be read.
    pub fn sole_namespace(&self) -> StorageResult<NamespaceId> {
        let live = self.live_namespaces()?;
        match live.as_slice() {
            [(id, _)] => Ok(*id),
            [] => Err(StorageError::NoNamespace {
                path: self.data_dir.display().to_string(),
            }),
            many => Err(StorageError::SeveralNamespaces {
                path: self.data_dir.display().to_string(),
                names: many.iter().map(|(_, name)| name.clone()).collect(),
            }),
        }
    }

    /// The catalog's anchor namespace: the live namespace of the lowest id,
    /// which a member's own database handle works in. Every other namespace
    /// is reached by a session naming it.
    ///
    /// # Errors
    ///
    /// [`StorageError::NoNamespace`] when the catalog holds none, or the
    /// catalog cannot be read.
    pub fn anchor_namespace(&self) -> StorageResult<NamespaceId> {
        self.live_namespaces()?
            .into_iter()
            .map(|(id, _)| id)
            .min()
            .ok_or_else(|| StorageError::NoNamespace {
                path: self.data_dir.display().to_string(),
            })
    }

    /// The engine of a member of a group: bound to the catalog's anchor
    /// namespace when it holds one, or, for a member whose namespaces arrive
    /// with its group's catalog, on its first use once they have. Creates no
    /// namespace: a store that joins a group brings none of its own.
    #[must_use]
    pub fn member_engine(self: &Arc<Self>) -> StorageEngine {
        let engine = StorageEngine {
            deployment: Arc::clone(self),
            bound: std::sync::OnceLock::new(),
        };
        // Bound now when it can be: a member restarting over its namespace.
        drop(engine.bound());
        engine
    }

    /// Create namespace `name` in this store's catalog and return its id.
    /// For a store that is not a member of a group: a member's catalog
    /// changes through its group's log.
    ///
    /// # Errors
    ///
    /// [`StorageError::NamespaceRefused`] for a name no namespace may have,
    /// one a live namespace holds, or a store holding a group's history; a
    /// write failure.
    pub fn create_namespace(&self, name: &str) -> StorageResult<NamespaceId> {
        self.create_namespace_with(
            name,
            coordinode_core::namespace::NamespaceStorage::default(),
        )
    }

    /// [`Self::create_namespace`] with the data-block storage settings
    /// `storage`; unset ones inherit the deployment's.
    ///
    /// # Errors
    ///
    /// As [`Self::create_namespace`]; [`StorageError::NamespaceRefused`] for
    /// a codec this build does not carry.
    pub fn create_namespace_with(
        &self,
        name: &str,
        storage: coordinode_core::namespace::NamespaceStorage,
    ) -> StorageResult<NamespaceId> {
        let refused = |reason: String| StorageError::NamespaceRefused {
            name: name.to_owned(),
            reason,
        };
        coordinode_core::namespace::validate_namespace_name(name)
            .map_err(|e| refused(e.to_string()))?;
        self.refuse_local_catalog_change()
            .map_err(|e| refused(e.to_string()))?;
        // Before the commit: a namespace whose codec this build cannot write
        // would stay in the catalog and never open.
        crate::engine::config::namespace_codecs(&storage).map_err(|e| refused(e.to_string()))?;
        let token = crate::engine::metadata::namespace_token();
        self.commit_command(
            coordinode_core::txn::proposal::MetadataCommand::CreateNamespace {
                name: name.to_owned(),
                token,
                storage,
            },
        )?;
        let taken = || refused("a live namespace has the name".into());
        let id = crate::engine::metadata::namespace_by_name(self, name)?.ok_or_else(taken)?;
        match crate::engine::metadata::namespace_record(self, id)? {
            Some(record) if record.token == token => Ok(id),
            _ => Err(taken()),
        }
    }

    /// Drop the live namespace `name` from this store's catalog and return
    /// the id it had: from here on nothing reads or writes it, and its trees
    /// are removed. For a store that is not a member of a group.
    ///
    /// # Errors
    ///
    /// [`StorageError::NoSuchNamespace`] when no live namespace has the
    /// name; [`StorageError::NamespaceRefused`] on a store holding a group's
    /// history; a write failure.
    pub fn drop_namespace(&self, name: &str) -> StorageResult<NamespaceId> {
        let id = crate::engine::metadata::namespace_by_name(self, name)?.ok_or_else(|| {
            StorageError::NoSuchNamespace {
                name: name.to_owned(),
            }
        })?;
        self.refuse_local_catalog_change()
            .map_err(|e| StorageError::NamespaceRefused {
                name: name.to_owned(),
                reason: e.to_string(),
            })?;
        self.commit_command(
            coordinode_core::txn::proposal::MetadataCommand::DropNamespace { namespace: id },
        )?;
        Ok(id)
    }

    /// Change the storage settings `change` names of the live namespace
    /// `name`, keeping the others; its trees write with them from their next
    /// flush or compaction. For a store that is not a member of a group.
    ///
    /// # Errors
    ///
    /// [`StorageError::NoSuchNamespace`] when no live namespace has the
    /// name; [`StorageError::NamespaceRefused`] on a store holding a group's
    /// history, or for a codec this build does not carry; a write failure.
    pub fn set_namespace_storage(
        &self,
        name: &str,
        change: coordinode_core::namespace::NamespaceStorage,
    ) -> StorageResult<()> {
        let namespace = self.namespace_id(name)?;
        // The codecs are checked before the commit: the trees take the change
        // once the catalog holds it, too late to refuse it.
        self.refuse_local_catalog_change()
            .and_then(|()| crate::engine::config::namespace_codecs(&change))
            .map_err(|e| StorageError::NamespaceRefused {
                name: name.to_owned(),
                reason: e.to_string(),
            })?;
        self.commit_command(
            coordinode_core::txn::proposal::MetadataCommand::SetNamespaceStorage {
                namespace,
                change,
            },
        )
    }

    /// The storage settings of the live namespace called `name`.
    ///
    /// # Errors
    ///
    /// [`StorageError::NoSuchNamespace`] when none is; the catalog cannot be
    /// read.
    pub fn namespace_storage(
        &self,
        name: &str,
    ) -> StorageResult<coordinode_core::namespace::NamespaceStorage> {
        let id = self.namespace_id(name)?;
        Ok(crate::engine::metadata::namespace_record(self, id)?
            .map(|record| record.storage)
            .unwrap_or_default())
    }

    /// The live namespace called `name`.
    ///
    /// # Errors
    ///
    /// [`StorageError::NoSuchNamespace`] when none is; the catalog cannot be
    /// read.
    pub fn namespace_id(&self, name: &str) -> StorageResult<NamespaceId> {
        crate::engine::metadata::namespace_by_name(self, name)?.ok_or_else(|| {
            StorageError::NoSuchNamespace {
                name: name.to_owned(),
            }
        })
    }

    /// The live namespaces, with their names, in id order.
    ///
    /// # Errors
    ///
    /// The catalog cannot be read.
    pub fn live_namespaces(&self) -> StorageResult<Vec<(NamespaceId, String)>> {
        Ok(crate::engine::metadata::namespaces(self)?
            .into_iter()
            .filter(|(_, record)| record.state == coordinode_core::namespace::NamespaceState::Live)
            .map(|(id, record)| (id, record.name))
            .collect())
    }

    /// This store bound to the live namespace called `name`.
    ///
    /// # Errors
    ///
    /// As [`Self::namespace_id`]; the namespace's trees cannot be opened.
    pub fn engine_named(&self, name: &str) -> StorageResult<StorageEngine> {
        self.engine(self.namespace_id(name)?)
    }

    /// Refuse a catalog change decided here for a store whose order is a
    /// group's log, which the change would bypass.
    fn refuse_local_catalog_change(&self) -> StorageResult<()> {
        if self.group_history || self.raft_fence().is_some() {
            return Err(StorageError::InvalidConfig(
                "this store holds a group's history: its catalog changes through the group's log"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Give this store, which no group's log orders, its deployment identity
    /// unless it is bound to one: what is taken of it from here on names the
    /// history it belongs to. The first identity recorded stands, whoever
    /// else founds one meanwhile.
    ///
    /// # Errors
    ///
    /// [`StorageError::HistoryDomainMissing`] when the store holds history but
    /// has lost its binding: none is minted over it. The records cannot be
    /// read or written.
    fn found_deployment(&self) -> StorageResult<()> {
        use crate::engine::metadata;

        if metadata::bound_deployment(self)?.is_some() {
            return Ok(());
        }
        self.refuse_local_catalog_change()?;
        self.commit_command(
            coordinode_core::txn::proposal::MetadataCommand::RecordDeployment {
                id: metadata::founding_candidate(self)?,
            },
        )
    }

    /// Decide and apply `command` in this store's own order, logged in its
    /// journal when it keeps one.
    fn commit_command(
        &self,
        command: coordinode_core::txn::proposal::MetadataCommand,
    ) -> StorageResult<()> {
        let mutations = [Mutation::Command(command)];
        let (commit_ts, _held) = self.pending_commits.obligate(|| self.next_seqno());
        if self.oplog.is_some() {
            return self.commit_journaled(&mutations, commit_ts);
        }
        self.apply_proposal_at(&mutations, commit_ts)?;
        // No journal keeps it: the catalog's records are made durable before
        // the change is answered, as a namespace outlives any write into it.
        self.write_out(
            TreeId::system(Partition::Deployment),
            self.system_tree(Partition::Deployment)?,
        )
    }

    /// See through the catalog changes `effects`, just applied, make: the
    /// set of a namespace they mark dropping is taken out of the engine and
    /// its trees removed once nothing holds them.
    fn note_catalog(&self, effects: &[Mutation]) {
        use coordinode_core::namespace::{
            NamespaceRecord, NamespaceState, decode_namespace_record_key,
        };
        for effect in effects {
            let Mutation::Put {
                partition: coordinode_core::txn::proposal::PartitionId::Deployment,
                key,
                value,
            } = effect
            else {
                continue;
            };
            let Some(id) = decode_namespace_record_key(key) else {
                continue;
            };
            match NamespaceRecord::decode(value) {
                Some(record) if record.state == NamespaceState::Dropping => {
                    self.retire_namespace(id);
                    // After it: a close still running records nothing now.
                    self.forget_closed_set(id);
                }
                Some(record) => self.apply_namespace_storage(id, record.storage),
                None => {}
            }
        }
    }

    /// Remove what is recorded of the trees of namespace `id`, dropped, in a
    /// store with a journal of its own.
    fn forget_closed_set(&self, id: NamespaceId) {
        if self.coverage.is_none() {
            return;
        }
        let forgotten = self.system_tree(Partition::Deployment).and_then(|records| {
            if closed_sets::recorded(records, id)? {
                records.remove(closed_sets::key(id), self.next_seqno());
                self.coordinator.flush_trigger().wrote_unmeasured();
            }
            Ok(())
        });
        if let Err(e) = forgotten {
            // Its trees are never opened again: nothing reads the record.
            tracing::warn!(%id, error = %e, "the record of a dropped namespace's trees stays");
        }
    }

    /// Have namespace `id`'s open trees write with `storage` from their next
    /// flush or compaction on, and tables opened later too: a committed
    /// change applies where it lands, without a rewrite. Data already
    /// written keeps the codec its tables recorded until compaction rewrites
    /// it. A namespace not open takes the settings when it opens, one being
    /// opened or closed before it publishes its set.
    fn apply_namespace_storage(
        &self,
        id: NamespaceId,
        storage: coordinode_core::namespace::NamespaceStorage,
    ) {
        if let Some(set) = self.note_namespace_storage(id, storage) {
            self.apply_storage_to(id, &set, storage);
        }
    }

    /// Have `set`, namespace `id`'s, write with `storage`.
    fn apply_storage_to(
        &self,
        id: NamespaceId,
        set: &SetTrees,
        storage: coordinode_core::namespace::NamespaceStorage,
    ) {
        let _change = set.config_change();
        set.set_storage(storage);
        let retune = |part: Partition, tree: &lsm_tree::AnyTree| {
            let policy = match self
                .opener
                .config
                .namespace_compression_policy(part, &storage)
            {
                Ok(policy) => policy,
                Err(e) => {
                    tracing::warn!(%id, error = %e, "namespace codecs not applied");
                    return;
                }
            };
            let inner = match tree {
                lsm_tree::AnyTree::Standard(t) => t,
                lsm_tree::AnyTree::Blob(bt) => &bt.index,
            };
            if let Err(e) = inner
                .update_runtime_config(|cfg| cfg.data_block_compression_policy = policy.clone())
            {
                tracing::warn!(%id, error = %e, "namespace codecs not applied to a tree");
            }
        };
        for (tree_id, tree) in set.iter() {
            retune(tree_id.part, tree);
        }
        #[cfg(feature = "columnar")]
        if let Some(registry) = set.columnar() {
            for table_id in registry.table_ids() {
                registry.with_live(&table_id, |tree| retune(Partition::Node, tree));
            }
        }
    }

    /// Close the trees of every namespace that nothing holds and nothing
    /// reached since the previous call: a namespace's trees hold memtables,
    /// open files and compaction bookkeeping, which grow with the namespaces
    /// open rather than with those that exist. Each is flushed first and
    /// opens again from disk on its next use, which waits for the closed
    /// trees to let go of their directories. The number of namespaces
    /// closed.
    ///
    /// # Errors
    ///
    /// A flush failure; the namespace it struck stays open.
    pub fn close_idle_namespaces(&self) -> StorageResult<usize> {
        let mut closed = 0;
        for namespace in self.coordinator.sets().namespace_ids() {
            let Some(set) = self.coordinator.sets().namespace(namespace) else {
                continue;
            };
            // Held by a handle (a session, a write batch, a monitor pass),
            // or reached since the last pass: in use.
            if set.take_touched() || Arc::strong_count(&set) > 2 {
                continue;
            }
            #[cfg(feature = "columnar")]
            if set.columnar().is_some_and(|r| Arc::strong_count(r) > 1) {
                continue;
            }
            // An open or close of it runs: in use.
            let Some(mut turn) = self.try_namespace_turn(namespace) else {
                continue;
            };
            // Out of the map first: from here no use reaches the set but
            // through the open, which waits for this turn. Gone already:
            // dropped meanwhile.
            let Some(taken) = turn.take_unwritten() else {
                continue;
            };
            drop(set);
            let set = match Arc::try_unwrap(taken) {
                Ok(set) => set,
                // A handle taken between the look and the removal.
                Err(shared) => {
                    turn.put_back(shared);
                    continue;
                }
            };
            // The trees hold what reached them in memtables only: written
            // to tables before they close, or the next open would lose it.
            if let Err(e) = self.write_out_closing(&set, &turn) {
                turn.put_back(Arc::new(set));
                return Err(e);
            }
            turn.put_closing(set.close());
            tracing::debug!(%namespace, "idle namespace closed");
            closed += 1;
        }
        Ok(closed)
    }

    /// Write to tables, durably, what `set`, taken out of the engine under
    /// `turn` to be closed, holds in memory, and record in a store with a
    /// journal of its own what its trees then hold of that journal.
    ///
    /// # Errors
    ///
    /// A flush or a read failure; nothing is recorded and the set stays
    /// listed for a purge.
    fn write_out_closing(
        &self,
        set: &SetTrees,
        turn: &namespace_gates::Turn<'_>,
    ) -> StorageResult<()> {
        let flush = || {
            set.iter()
                .try_for_each(|(id, tree)| self.persist_memtables_in_order(Some(id), tree, true))
                .and_then(|()| self.flush_tables_of(set))
        };
        flush()?;
        let Some(coverage) = &self.coverage else {
            self.sync_endpoint_devices()?;
            return turn.written(None);
        };
        // No fold writes to the trees from here on. One that listed them
        // before they left the engine may have since the flush: what is
        // recorded is what the tables hold.
        let _folded = coverage.lock_folded();
        flush()?;
        self.sync_endpoint_devices()?;
        let mut held = closed_sets::HeldSet::of_closed();
        for (id, tree) in set.iter() {
            held.add_tree(id.part, &TreeCoverage::read(tree, Domain::Journal)?);
        }
        #[cfg(feature = "columnar")]
        if let Some(registry) = set.columnar() {
            for table_id in registry.table_ids() {
                if let Some(tree) = registry.get(&table_id) {
                    let table = TreeCoverage::read(&tree, Domain::Journal)?;
                    held.add_table(table_id, &table, u64::MAX);
                }
            }
        }
        // Tables this build does not open hold what they held.
        #[cfg(not(feature = "columnar"))]
        if let Scope::Namespace(namespace) = set.scope()
            && let Some(recorded) = self
                .system_tree(Partition::Deployment)?
                .get(closed_sets::key(namespace), lsm_tree::SeqNo::MAX)?
        {
            held.keep_tables_of(closed_sets::HeldSet::decode(&recorded)?);
        }
        turn.written(Some(held.encode()?))
    }

    /// Flush the memtables of every table of `set`'s namespace.
    fn flush_tables_of(&self, set: &SetTrees) -> StorageResult<()> {
        #[cfg(feature = "columnar")]
        if let Some(registry) = set.columnar() {
            self.flush_tables(registry)?;
        }
        #[cfg(not(feature = "columnar"))]
        let _ = set;
        Ok(())
    }

    /// Write what the tables of `registry` hold in memory to table files. A
    /// table dropped or closed meanwhile has nothing left to write.
    #[cfg(feature = "columnar")]
    fn flush_tables(&self, registry: &crate::columnar::ColumnarTableRegistry) -> StorageResult<()> {
        for table_id in registry.table_ids() {
            registry
                .with_live(&table_id, |tree| {
                    self.persist_memtables_in_order(None, tree, true)
                })
                .unwrap_or(Ok(()))?;
        }
        Ok(())
    }

    /// Retire every namespace this store holds, open or closed for being
    /// idle, that the catalog no longer holds live: what a catalog replaced
    /// whole (a snapshot of another member installed) leaves to settle, since
    /// no drop command passed through this store for it.
    /// A namespace the new catalog holds and this store has not opened opens
    /// on first use, as any created since the open.
    ///
    /// # Errors
    ///
    /// The catalog cannot be read.
    pub fn adopt_catalog(&self) -> StorageResult<()> {
        let live: std::collections::BTreeSet<NamespaceId> = self
            .live_namespaces()?
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        for namespace in self.held_namespaces() {
            if !live.contains(&namespace) {
                self.retire_namespace(namespace);
            }
        }
        // The catalog is ahead of what this store held, so a namespace it
        // does not name is dropped, open here or not.
        for (key, _) in coverage::openings(self.system_tree(Partition::Deployment)?)? {
            if let Some(namespace) = coverage::opening_of(&key)
                && !live.contains(&namespace)
            {
                self.forget_opening(namespace);
            }
        }
        Ok(())
    }

    /// The value of `key` in the system set's `part` at `snapshot`.
    ///
    /// # Errors
    ///
    /// As [`Self::system_get`]; the snapshot is no longer retained.
    pub fn system_snapshot_get(
        &self,
        snapshot: &lsm_tree::SeqNo,
        part: Partition,
        key: &[u8],
    ) -> StorageResult<Option<bytes::Bytes>> {
        let value = self.system_tree(part)?.get(key, *snapshot)?;
        Ok(crate::engine::revision::user_bytes(part, key, value)?)
    }

    /// The records of the system set's `part` under `prefix` now, in key
    /// order.
    ///
    /// # Errors
    ///
    /// `part` has no tree in the system set.
    pub fn system_prefix_scan(&self, part: Partition, prefix: &[u8]) -> StorageResult<StorageIter> {
        self.scan_system_now(part, prefix)
    }

    /// [`Self::system_prefix_scan`] newest key first.
    ///
    /// # Errors
    ///
    /// As [`Self::system_prefix_scan`].
    pub fn system_prefix_scan_rev(
        &self,
        part: Partition,
        prefix: &[u8],
    ) -> StorageResult<StorageIter> {
        Ok(Box::new(self.scan_system_now(part, prefix)?.rev()))
    }
}

impl StorageEngine {
    /// What the retention window holds on disk for `part` beyond its live
    /// version: the tables compactions inside the window consumed, kept for
    /// the snapshots that still see them. See
    /// [`crate::engine::retention_stats`].
    pub fn retained_history(
        &self,
        part: Partition,
    ) -> StorageResult<crate::engine::retention_stats::RetainedHistory> {
        crate::engine::retention_stats::retained_history(self.tree(part)?)
    }

    /// [`Self::retained_history`] for every partition, in `Partition::all()`
    /// order.
    pub fn retained_history_all(
        &self,
    ) -> StorageResult<Vec<(Partition, crate::engine::retention_stats::RetainedHistory)>> {
        let mut out = Vec::with_capacity(Partition::all().len());
        for &part in Partition::all() {
            out.push((part, self.retained_history(part)?));
        }
        Ok(out)
    }

    /// Read a value by key from the given partition.
    ///
    /// Read path with tiered cache:
    ///   1. Tiered cache (NVMe/SSD layers) → hit → return
    ///   2. LSM storage (DRAM block cache → persistent storage) → populate cache → return
    ///   3. Miss → None
    pub fn get(&self, part: Partition, key: &[u8]) -> StorageResult<Option<bytes::Bytes>> {
        self.get_latest_with(part, key, || self.coordinator.current_seqno())
    }

    /// The latest value of `key` in `part`, handed to `inspect` where the
    /// tree holds it instead of copied out: what [`Self::with_snapshot_value`]
    /// is to a snapshot read. As there, the tiered cache is passed by: a hit
    /// in it is a copy read from its file.
    ///
    /// # Errors
    ///
    /// As [`Self::get`].
    pub fn with_latest_value<R>(
        &self,
        part: Partition,
        key: &[u8],
        inspect: impl FnOnce(Option<&[u8]>) -> R,
    ) -> StorageResult<R> {
        self.with_latest_from(part, key, || self.coordinator.current_seqno(), inspect)
    }

    /// [`Self::with_latest_value`] reading the latest seqno from `latest`.
    fn with_latest_from<R>(
        &self,
        part: Partition,
        key: &[u8],
        latest: impl FnMut() -> lsm_tree::SeqNo,
        inspect: impl FnOnce(Option<&[u8]>) -> R,
    ) -> StorageResult<R> {
        let value = self.latest_stored(part, key, latest)?;
        let payload = match &value {
            Some(stored) if crate::engine::revision::stamped(part, key) => {
                Some(crate::engine::revision::payload_of(stored)?)
            }
            Some(stored) => Some(&stored[..]),
            None => None,
        };
        if payload.is_some() {
            self.access_tracker.record(self.tree_id(part), key);
        }
        Ok(inspect(payload))
    }

    /// [`Self::get`] reading the latest seqno from `latest`.
    fn get_latest_with(
        &self,
        part: Partition,
        key: &[u8],
        latest: impl FnMut() -> lsm_tree::SeqNo,
    ) -> StorageResult<Option<bytes::Bytes>> {
        // Check tiered cache first. A miss takes the key's ticket before the
        // tree read, so the value is cached only if no write was invalidated
        // since. Entries are this namespace's tree's: the same key of
        // another namespace is another entry.
        let id = self.tree_id(part);
        let ticket = match &self.tiered_cache {
            Some(cache) => {
                if let Some(value) = cache.get(id, key) {
                    self.access_tracker.record(id, key);
                    return Ok(Some(value));
                }
                Some(cache.ticket(id, key))
            }
            None => None,
        };

        // Fall through to LSM storage.
        let value = self.latest_stored(part, key, latest)?;

        match crate::engine::revision::user_bytes(part, key, value)? {
            Some(bytes) => {
                if let (Some(cache), Some(ticket)) = (&self.tiered_cache, ticket) {
                    let weight = self.resolve_cache_weight(cache, part, &bytes);
                    cache.fill(id, key, &bytes, weight, ticket);
                }
                self.access_tracker.record(id, key);
                Ok(Some(bytes))
            }
            None => Ok(None),
        }
    }

    /// The value the tree of `part` holds under `key` at the seqno `latest`
    /// gives, its stamp included.
    fn latest_stored(
        &self,
        part: Partition,
        key: &[u8],
        mut latest: impl FnMut() -> lsm_tree::SeqNo,
    ) -> StorageResult<Option<lsm_tree::UserValue>> {
        let tree = self.tree(part)?;
        let mut seqno = latest();
        loop {
            let mut buf = Vec::new();
            let Some(stored) = self.stored_key(part, key, &mut buf) else {
                return Ok(None);
            };
            match tree.get(stored, seqno) {
                Ok(value) => return Ok(value),
                // The tree's content was replaced after the seqno was taken
                // and no longer answers below the replacement. The latest is
                // what was asked for, so the read takes it again, its key's
                // address included, once the clock has moved past the
                // replacement; without that progress the refusal stands.
                Err(lsm_tree::Error::SnapshotBelowRetention {
                    requested,
                    oldest_retained,
                }) => {
                    let next = latest();
                    if next <= seqno || next <= oldest_retained {
                        return Err(lsm_tree::Error::SnapshotBelowRetention {
                            requested,
                            oldest_retained,
                        }
                        .into());
                    }
                    seqno = next;
                }
                Err(e) => return Err(e.into()),
            }
        }
    }

    /// Batch point lookup: resolve many keys in one call, returning a value
    /// (or `None`) per input key in the same order.
    ///
    /// Cache-resident keys are served from the tiered cache; the remaining
    /// keys are fetched from the LSM tree through a single
    /// [`lsm_tree::AbstractTree::multi_get`], which acquires the version
    /// snapshot once and batches the bloom-filter + SST traversal for the whole
    /// set — materially cheaper than calling [`Self::get`] in a loop (each of
    /// which re-pins the snapshot and descends independently). Use this whenever
    /// a known set of keys is resolved together (e.g. materializing the node
    /// records behind an index or vector-search result set).
    pub fn multi_get(
        &self,
        part: Partition,
        keys: &[&[u8]],
    ) -> StorageResult<Vec<Option<bytes::Bytes>>> {
        let mut out: Vec<Option<bytes::Bytes>> = vec![None; keys.len()];
        self.multi_get_each(part, keys, None, |slot, value: Option<StoredValue<'_>>| {
            out[slot] = value.map(StoredValue::to_bytes);
            Ok::<(), StorageError>(())
        })?;
        Ok(out)
    }

    /// [`Self::multi_get`] handing each key's value to `each` as the store
    /// holds it, instead of copying it out: `each` gets the key's index and
    /// its value or `None`, once per key, in the order of the keys, and keeps
    /// what it wants. A reader holding to a memory budget charges a value
    /// before it copies or decodes it. A value the tiered cache serves is the
    /// cache's; one read from the tree is a view into its block, copied only
    /// into the cache when the cache takes it. Under `budget`, the lists this
    /// read keeps aside for the keys are charged before they exist; the index
    /// partition's translation of generation keys keeps buffers it does not
    /// charge.
    ///
    /// # Errors
    ///
    /// A storage failure, the budget's refusal, or what `each` returns.
    pub fn multi_get_each<E: From<StorageError> + From<coordinode_core::budget::BudgetStop>>(
        &self,
        part: Partition,
        keys: &[&[u8]],
        budget: Option<&coordinode_core::budget::QueryBudget>,
        mut each: impl FnMut(usize, Option<StoredValue<'_>>) -> Result<(), E>,
    ) -> Result<(), E> {
        // What the cache answers waits for its turn among the keys the tree
        // answers: a shared handle to the cache's own value, not a copy.
        let cached = match &self.tiered_cache {
            Some(_) => {
                core::mem::size_of::<crate::cache::tiered::FillTicket>()
                    + core::mem::size_of::<(usize, bytes::Bytes)>()
            }
            None => 0,
        };
        let _scratch = reserve_slots(
            budget,
            keys.len(),
            core::mem::size_of::<usize>() + core::mem::size_of::<&[u8]>() + cached,
        )?;
        // Split cache hits from misses; only the misses go to the tree, each
        // with its ticket taken before the read (see `get`). Each list holds
        // room for exactly the keys.
        let mut miss_idx: Vec<usize> = Vec::with_capacity(keys.len());
        let mut miss_keys: Vec<&[u8]> = Vec::with_capacity(keys.len());
        let from_cache = if cached == 0 { 0 } else { keys.len() };
        let mut tickets = Vec::with_capacity(from_cache);
        let mut hits: Vec<(usize, bytes::Bytes)> = Vec::with_capacity(from_cache);
        let id = self.tree_id(part);
        for (i, key) in keys.iter().enumerate() {
            if let Some(cache) = &self.tiered_cache {
                if let Some(value) = cache.get(id, key) {
                    self.access_tracker.record(id, key);
                    hits.push((i, value));
                    continue;
                }
                tickets.push(cache.ticket(id, key));
            }
            miss_idx.push(i);
            miss_keys.push(key);
        }

        // Before the values, to go after them; the cache alone needs none.
        let mut lists = TreeReadLists {
            paid: None,
            while_reading: 0,
        };
        let values = if miss_keys.is_empty() {
            Vec::new()
        } else {
            lists = TreeReadLists::reserve(budget, miss_keys.len())?;
            self.stored_multi_get_stamped(part, &miss_keys, self.coordinator.current_seqno())?
        };
        lists.read();

        let mut hits = hits.into_iter().peekable();
        for (n, (slot, value)) in miss_idx.into_iter().zip(values).enumerate() {
            while let Some((i, value)) = hits.next_if(|(i, _)| *i < slot) {
                each(i, Some(StoredValue::Cached(&value)))?;
            }
            let Some(stored) = value else {
                each(slot, None)?;
                continue;
            };
            // A view of the payload inside the tree's buffer: no copy.
            let (v, revision) = crate::engine::revision::record_of(part, keys[slot], &stored)
                .map_err(StorageError::from)?;
            self.access_tracker.record(id, keys[slot]);
            match (&self.tiered_cache, tickets.get(n)) {
                (Some(cache), Some(ticket)) => {
                    let bytes = bytes::Bytes::copy_from_slice(v);
                    let weight = self.resolve_cache_weight(cache, part, &bytes);
                    cache.fill(id, keys[slot], &bytes, weight, *ticket);
                    each(slot, Some(StoredValue::Cached(&bytes)))?;
                }
                _ => each(slot, Some(StoredValue::Tree(v, revision)))?,
            }
        }
        for (i, value) in hits {
            each(i, Some(StoredValue::Cached(&value)))?;
        }
        Ok(())
    }

    /// Write a key-value pair to the given partition.
    /// Invalidates any cached entry for this key.
    ///
    /// Admitted on the owned footprint first: a write that does not fit
    /// beside what the endpoints hold and owe returns
    /// [`StorageError::CapacityExhausted`] without inserting.
    pub fn put(&self, part: Partition, key: &[u8], value: &[u8]) -> StorageResult<()> {
        let _admitted = self.admit_partition_write(
            [part],
            crate::engine::footprint::footprint_of((key.len() + value.len()) as u64, 1),
        )?;
        self.write_point(part, key, value)
    }

    /// Write a record of what the group already decided, without admitting it
    /// again: the applies cannot pass it, so refusing it for the room of a
    /// write that applies after it would stop the member with both undone.
    /// Its files are held to the endpoint's limit as every tree's are. As
    /// durable as the applied entries around it: the next flush covers it.
    ///
    /// # Errors
    ///
    /// The write itself fails.
    pub fn record_applied(&self, record: AppliedRecord<'_>) -> StorageResult<()> {
        use coordinode_core::group;
        let part = Partition::Deployment;
        match record {
            AppliedRecord::Membership(encoded) => {
                self.write_point(part, group::APPLIED_MEMBERSHIP_KEY, encoded)
            }
            AppliedRecord::RetiredIdentity(identity) => {
                self.write_point(part, &group::retired_identity_key(identity), &[])
            }
            AppliedRecord::HistoryDomain(domain) => {
                self.write_point(part, group::DEPLOYMENT_KEY, domain.as_bytes())
            }
        }
    }

    /// Write an optional record (a derived copy nothing depends on) at `key`
    /// of `part`, unless the owned footprint has no room for it now: then
    /// nothing is written and `false` is answered, before any reclamation
    /// the write would otherwise wait for. Writes that must land keep their
    /// own admission.
    ///
    /// # Errors
    ///
    /// The write itself fails.
    pub fn put_optional(&self, part: Partition, key: &[u8], value: &[u8]) -> StorageResult<bool> {
        let Some(_admitted) = self.admit_optional((key.len() + value.len()) as u64)? else {
            return Ok(false);
        };
        self.write_point(part, key, value)?;
        Ok(true)
    }

    /// Ask the storage maintenance to count the copies the bound namespace
    /// stored before this open: a fill found the count not done. Only a
    /// namespace that asked is counted.
    ///
    /// # Errors
    ///
    /// The engine is bound to no namespace.
    pub fn request_copy_count(&self) -> StorageResult<()> {
        self.bound()?.set.request_copy_count();
        // A count already asked for is running: the maintenance goes on with
        // it unwoken.
        if self.coordinator.sets().request_copy_counts() {
            self.compaction_wake.notify();
        }
        Ok(())
    }

    /// The working set of the bound namespace's derived copies, locked, or
    /// `None` while another caller holds it: work on optional copies is
    /// skipped rather than waited for.
    ///
    /// # Errors
    ///
    /// The engine is bound to no namespace.
    pub fn try_copy_book(
        &self,
    ) -> StorageResult<Option<parking_lot::MutexGuard<'_, crate::engine::copy_book::CopyBook>>>
    {
        Ok(self.bound()?.set.copy_book().try_lock())
    }

    /// Write `value` at `key` of `part`, its admission already granted.
    fn write_point(&self, part: Partition, key: &[u8], value: &[u8]) -> StorageResult<()> {
        let mut addressing = self.addressing(part)?;
        let point = addressing.point(key)?.to_vec();
        let staging = addressing.staging_point(key).map(<[u8]>::to_vec);
        self.apply_single(part, |seqno| {
            let value = crate::engine::revision::stored(part, key, value, seqno)?;
            let mut batch = lsm_tree::WriteBatch::with_capacity(3);
            match staging {
                Some(staging) => {
                    batch.insert(point, value.clone());
                    batch.insert(staging, value);
                }
                None => batch.insert(point, value),
            }
            Ok(batch)
        })?;
        let id = self.tree_id(part);
        self.write_taps.wrote(id, [key]);
        if let Some(cache) = &self.tiered_cache {
            cache.remove(id, key);
        }
        Ok(())
    }

    /// Move the record at `key` from partition `from` to partition `to` as
    /// it is stored, its revision included: the same write, kept, now read
    /// from `to`. Returns whether there was a record to move.
    ///
    /// # Errors
    ///
    /// A partition has no tree here, or a read or write fails.
    pub fn move_record(&self, from: Partition, to: Partition, key: &[u8]) -> StorageResult<bool> {
        let mut buf = Vec::new();
        let Some(stored) = self.stored_key(from, key, &mut buf) else {
            return Ok(false);
        };
        let Some(value) = self
            .tree(from)?
            .get(stored, self.coordinator.current_seqno())?
        else {
            return Ok(false);
        };
        self.put_stored(to, key, &value)?;
        self.delete(from, key)?;
        Ok(true)
    }

    /// Write back a row read as stored ([`Self::snapshot_prefix_scan_stored`]):
    /// its value already carries its revision, which the write keeps.
    pub(crate) fn put_stored(
        &self,
        part: Partition,
        key: &[u8],
        stored: &[u8],
    ) -> StorageResult<()> {
        let _admitted = self.admit_partition_write(
            [part],
            crate::engine::footprint::footprint_of((key.len() + stored.len()) as u64, 1),
        )?;
        self.put_admitted(part, key, stored)
    }

    /// [`Self::put_stored`] of a row whose room is already accounted for.
    fn put_admitted(&self, part: Partition, key: &[u8], stored: &[u8]) -> StorageResult<()> {
        let mut addressing = self.addressing(part)?;
        let mut batch = lsm_tree::WriteBatch::with_capacity(3);
        batch.insert(addressing.point(key)?, stored);
        if let Some(staging) = addressing.staging_point(key) {
            batch.insert(staging, stored);
        }
        self.apply_single(part, |_| Ok(batch))?;
        let id = self.tree_id(part);
        self.write_taps.wrote(id, [key]);
        if let Some(cache) = &self.tiered_cache {
            cache.remove(id, key);
        }
        Ok(())
    }

    /// Leave a value at `key` that no read gets past, as a damaged block
    /// does: shorter than the revision stamp every stored record ends with.
    /// For tests of what a walk reads before it stops.
    ///
    /// # Errors
    ///
    /// A storage failure.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn make_unreadable(&self, part: Partition, key: &[u8]) -> StorageResult<()> {
        self.put_stored(part, key, &[0])
    }

    /// Leave the live record at `key` here with its payload and no known
    /// commit, as a store brought from a release that kept none holds a
    /// record its evidence does not prove; nothing else changes. Whether a
    /// record was there. For tests of stores whose members prove different
    /// commits.
    ///
    /// # Errors
    ///
    /// A storage failure.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn forget_revision(&self, part: Partition, key: &[u8]) -> StorageResult<bool> {
        let Some(payload) = self.get(part, key)? else {
            return Ok(false);
        };
        let unknown =
            crate::engine::revision::stored(part, key, &payload, crate::engine::revision::UNKNOWN)?;
        self.put_stored(part, key, &unknown)?;
        Ok(true)
    }

    /// Apply one direct write, the batch `build` makes for the seqno it
    /// lands at (its key and a replacement's copy), at the next seqno.
    fn apply_single(
        &self,
        part: Partition,
        build: impl FnOnce(lsm_tree::SeqNo) -> StorageResult<lsm_tree::WriteBatch>,
    ) -> StorageResult<()> {
        let tree = self.tree(part)?;
        // Held until the data is in: no complete snapshot may cover its
        // seqno before.
        let (seqno, _landing) = self.pending_commits.admit_direct(|| self.next_seqno());
        let (added, memtable) = tree.apply_batch(build(seqno)?, seqno)?;
        self.coordinator
            .flush_trigger()
            .wrote(tree, part, added, memtable);
        Ok(())
    }

    /// Delete a key from the given partition.
    ///
    /// Admitted on the owned footprint like a put: a tombstone takes memtable
    /// bytes, then table bytes, until a compaction drops what it covers.
    pub fn delete(&self, part: Partition, key: &[u8]) -> StorageResult<()> {
        let _admitted = self.admit_partition_write(
            [part],
            crate::engine::footprint::footprint_of(key.len() as u64, 1),
        )?;
        self.delete_point(part, key)
    }

    /// Delete an optional record (a derived copy nothing depends on) at
    /// `key` of `part`, unless the owned footprint has no room for the
    /// tombstone now: then nothing is written and `false` is answered,
    /// before any reclamation the delete would otherwise wait for.
    ///
    /// # Errors
    ///
    /// The delete itself fails.
    pub fn delete_optional(&self, part: Partition, key: &[u8]) -> StorageResult<bool> {
        let Some(_admitted) = self.admit_optional(key.len() as u64)? else {
            return Ok(false);
        };
        self.delete_point(part, key)?;
        Ok(true)
    }

    /// Admit an optional write of about `bytes` on the owned footprint with
    /// no reclamation: `None` when it does not fit now.
    fn admit_optional(
        &self,
        bytes: u64,
    ) -> StorageResult<Option<crate::engine::footprint::Admitted>> {
        use crate::engine::footprint::Admit;
        if self.footprints.is_empty() {
            return Ok(Some(crate::engine::footprint::Admitted::default()));
        }
        if self.space.admit_free_space().is_err() {
            return Ok(None);
        }
        let bytes = crate::engine::footprint::footprint_of(bytes, 1);
        Ok(self
            .footprints
            .admit(bytes, Admit::Client.on_this_thread())
            .ok())
    }

    /// Delete `key` of `part`, its admission already granted.
    fn delete_point(&self, part: Partition, key: &[u8]) -> StorageResult<()> {
        let mut buf = Vec::new();
        // A generation with no installation here holds nothing to delete.
        if let Some(stored) = self.stored_key(part, key, &mut buf) {
            let mut batch = lsm_tree::WriteBatch::with_capacity(3);
            batch.remove(stored);
            let mut addressing = self.addressing(part)?;
            if let Some(staging) = addressing.staging_point(key) {
                batch.remove(staging);
            }
            self.apply_single(part, |_| Ok(batch))?;
        }
        let id = self.tree_id(part);
        self.write_taps.wrote(id, [key]);
        if let Some(cache) = &self.tiered_cache {
            cache.remove(id, key);
        }
        Ok(())
    }

    /// Delete the half-open range `[start, end)` of a partition with one MVCC
    /// range tombstone. Snapshot-aware and seqno'd, so it replicates and
    /// PITR-replays correctly; a compaction above the tombstone's seqno
    /// reclaims the tables it spans whole. Invalidates the partition's cache:
    /// the tombstone leaves the shadowed keys physically present, so a stale
    /// cache hit would otherwise return a deleted value, and the cache cannot
    /// range-query to invalidate precisely.
    ///
    /// Not capacity-gated — deleting frees space.
    pub fn remove_range(&self, part: Partition, start: &[u8], end: &[u8]) -> StorageResult<()> {
        // Every piece at one seqno: a snapshot sees the whole delete or none
        // of it, however many installations it spans.
        let addressing = self.addressing(part)?;
        let tree = self.tree(part)?;
        // Held across the tombstones: separate memtable writes, which no
        // complete snapshot may see in part.
        let (seqno, _landing) = self.pending_commits.admit_direct(|| self.next_seqno());
        let start = coverage::clamp_user_start(start);
        let ranges = addressing.range(start, end);
        let staging = addressing.staging_range(start, end);
        for (start, end) in ranges.into_iter().chain(staging) {
            if start < end {
                tree.remove_range(start, end, seqno);
            }
        }
        self.coordinator.flush_trigger().wrote_unmeasured();
        drop(_landing);
        let id = self.tree_id(part);
        self.write_taps.replaced(id);
        if let Some(cache) = &self.tiered_cache {
            cache.clear_partition(id);
        }
        Ok(())
    }

    /// Store a merge operand for the given key in the specified partition.
    ///
    /// The operand is lazily combined with the existing value during reads
    /// and compaction, using the partition's registered merge operator.
    ///
    /// For the `Adj` partition, operands are posting list deltas encoded
    /// via `crate::engine::merge::encode_add` / `encode_remove` / `encode_add_batch`.
    ///
    /// Invalidates any cached entry for this key (stale after merge).
    pub fn merge(&self, part: Partition, key: &[u8], operand: &[u8]) -> StorageResult<()> {
        self.merge_committed_at(part, key, operand, None)
    }

    /// [`Self::merge`] of an operand committed at `revision` already, which
    /// the record keeps; at `None` the merge is a commit of its own.
    fn merge_committed_at(
        &self,
        part: Partition,
        key: &[u8],
        operand: &[u8],
        revision: Option<u64>,
    ) -> StorageResult<()> {
        let _admitted = self.admit_partition_write(
            [part],
            crate::engine::footprint::footprint_of((key.len() + operand.len()) as u64, 1),
        )?;
        let mut addressing = self.addressing(part)?;
        let point = addressing.point(key)?.to_vec();
        let staging = addressing.staging_point(key).map(<[u8]>::to_vec);
        self.apply_single(part, |seqno| {
            let revision = revision.unwrap_or(seqno);
            let operand = crate::engine::revision::stored(part, key, operand, revision)?;
            let mut batch = lsm_tree::WriteBatch::with_capacity(3);
            match staging {
                Some(staging) => {
                    batch.merge(point, operand.clone());
                    batch.merge(staging, operand);
                }
                None => batch.merge(point, operand),
            }
            Ok(batch)
        })?;
        let id = self.tree_id(part);
        self.write_taps.wrote(id, [key]);
        if let Some(cache) = &self.tiered_cache {
            cache.remove(id, key);
        }
        Ok(())
    }

    /// Apply a single proposal [`Mutation`] to its target partition.
    ///
    /// Maps the partition-agnostic [`PartitionId`] the mutation carries to the
    /// physical [`Partition`] and dispatches to [`Self::put`] / [`Self::delete`]
    /// / [`Self::merge`]. Put/Delete write plain keys (the seqno oracle
    /// auto-stamps them); Merge writes the raw operand. This lets
    /// callers above the storage layer (background maintenance, proposal
    /// pipelines) apply mutations without naming a partition or key encoder.
    ///
    /// [`PartitionId`]: coordinode_core::txn::proposal::PartitionId
    pub fn apply_mutation(&self, mutation: &Mutation) -> StorageResult<()> {
        match mutation {
            Mutation::Put {
                partition,
                key,
                value,
            } => self.put(Partition::from(*partition), key, value),
            Mutation::Delete { partition, key } => self.delete(Partition::from(*partition), key),
            Mutation::Merge {
                partition,
                key,
                operand,
            } => self.merge(Partition::from(*partition), key, operand),
            Mutation::RemoveRange {
                partition,
                start,
                end,
            } => self.remove_range(Partition::from(*partition), start, end),
            // Each is resolved by the unit it belongs to: one of this
            // namespace for a namespace's work.
            Mutation::Command(_)
            | Mutation::Derive(_)
            | Mutation::Operation(_)
            | Mutation::TableRow { .. } => {
                if mutation.requires_namespace() {
                    self.apply_proposal_at(
                        &coordinode_core::txn::proposal::in_namespace(
                            self.namespace(),
                            [mutation.clone()],
                        ),
                        0,
                    )
                } else {
                    self.apply_proposal_at(std::slice::from_ref(mutation), 0)
                }
            }
            // Write nothing; an acting principal alone has no write to
            // authorize.
            Mutation::Effects(_) | Mutation::Namespace(_) | Mutation::Actor(_) => Ok(()),
        }
    }
}

impl Deployment {
    /// `mutations` with its metadata command replaced by the effects it has
    /// against the state held now, and whether those effects publish field
    /// bindings. Runs under `metadata_decisions`.
    ///
    /// A proposal carries at most one command: a second one in the same
    /// proposal would decide against state that lacks the first one's
    /// effects, so it is refused (it publishes nothing), the same way on
    /// every member.
    fn decide_commands(
        &self,
        mutations: &[Mutation],
        commit_ts: u64,
        actor: Option<&coordinode_core::access::PrincipalId>,
    ) -> StorageResult<(Vec<Mutation>, DictionaryChange)> {
        use coordinode_core::txn::proposal::MetadataCommand;
        let mut effects = Vec::with_capacity(mutations.len() + 1);
        let mut decided = false;
        let mut dictionary = DictionaryChange::None;
        // The namespace the rows and the command after the last marker
        // belong to.
        let mut namespace = None;
        for (at, mutation) in mutations.iter().enumerate() {
            let command = match mutation {
                Mutation::Command(command) => command,
                Mutation::Namespace(named) => {
                    namespace = Some(*named);
                    effects.push(mutation.clone());
                    continue;
                }
                _ => {
                    effects.push(mutation.clone());
                    continue;
                }
            };
            if decided {
                tracing::warn!(
                    ?command,
                    "a second metadata command in one proposal is refused"
                );
                continue;
            }
            decided = true;
            // A namespace's command decides against that namespace's records;
            // one of the deployment's against the deployment's alone.
            let decided_effects = if mutation.requires_namespace() {
                let namespace = namespace.ok_or(coordinode_core::txn::proposal::Unscoped { at })?;
                let scope = self.engine(namespace)?;
                crate::engine::metadata::decide(self, Some(&scope), command, commit_ts, actor)?
            } else {
                crate::engine::metadata::decide(self, None, command, commit_ts, actor)?
            };
            if !decided_effects.is_empty() {
                dictionary = match command {
                    MetadataCommand::RegisterFields { .. } => DictionaryChange::Extended,
                    MetadataCommand::AdoptFields { .. } => DictionaryChange::Replaced,
                    MetadataCommand::RegisterNames { .. }
                    | MetadataCommand::GrantNodeLease { .. }
                    | MetadataCommand::RecordGroupPair { .. }
                    | MetadataCommand::RecordDeployment { .. }
                    | MetadataCommand::ConditionalRegistryWrite { .. }
                    | MetadataCommand::CreateNamespace { .. }
                    | MetadataCommand::DropNamespace { .. }
                    | MetadataCommand::SetNamespaceStorage { .. }
                    | MetadataCommand::GrantAccess { .. }
                    | MetadataCommand::RevokeAccess { .. }
                    | MetadataCommand::RevokeGrant { .. }
                    | MetadataCommand::TransferAccess { .. }
                    | MetadataCommand::SetDeploymentRights { .. }
                    | MetadataCommand::CreateRole { .. }
                    | MetadataCommand::DropRole { .. }
                    | MetadataCommand::SetRoleEligible { .. }
                    | MetadataCommand::GrantRole { .. }
                    | MetadataCommand::RevokeRole { .. }
                    | MetadataCommand::TransferRole { .. } => DictionaryChange::None,
                };
            }
            effects.extend(decided_effects);
        }
        Ok((effects, dictionary))
    }

    /// Publish a dictionary change that has landed.
    fn note_dictionary(&self, change: DictionaryChange) {
        use std::sync::atomic::Ordering::AcqRel;
        match change {
            DictionaryChange::None => {}
            DictionaryChange::Extended => {
                self.field_dictionary_generation.fetch_add(1, AcqRel);
            }
            // The epoch moves first, so a reader that sees the new
            // generation also sees that it must reread everything.
            DictionaryChange::Replaced => {
                self.field_dictionary_epoch.fetch_add(1, AcqRel);
                self.field_dictionary_generation.fetch_add(1, AcqRel);
            }
        }
    }

    /// The field dictionary generation: it moves whenever a binding is
    /// applied here or a snapshot replaces the dictionary. A view of the
    /// dictionary read at one value covers every binding applied before it.
    pub fn field_dictionary_generation(&self) -> u64 {
        self.field_dictionary_generation
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// The field dictionary epoch: it moves when bindings may have landed
    /// below the frontier, which a view can only pick up by rereading all.
    pub fn field_dictionary_epoch(&self) -> u64 {
        self.field_dictionary_epoch
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Hold off metadata commands: none is decided or applied, and no field
    /// dictionary is read, until the guard drops. The two records of a binding
    /// land key by key, so a reader running beside their writer can find one
    /// without the other.
    pub(crate) fn metadata_exclusive(&self) -> parking_lot::MutexGuard<'_, ()> {
        self.metadata_decisions.lock()
    }

    /// Run `f` with metadata commands held off, for a writer that replaces
    /// field dictionary records outside an applied command (a snapshot
    /// install): no dictionary read sees the replacement half done.
    pub fn with_metadata_exclusive<R>(&self, f: impl FnOnce() -> R) -> R {
        let _exclusive = self.metadata_exclusive();
        f()
    }

    /// Record that the stored field dictionary changed other than through an
    /// applied command (a snapshot or restore installed records directly).
    pub fn note_field_dictionary_change(&self) {
        self.note_dictionary(DictionaryChange::Replaced);
    }

    /// Apply every mutation of one committed proposal at a single seqno: its
    /// commit timestamp (`seqno == commit_ts`). This is the one write
    /// path for a transaction's commit in every deployment mode: the embedded
    /// pipeline, the Raft state machine applying a replicated entry, and the
    /// direct no-pipeline commit all land here, so a snapshot read at
    /// `commit_ts` sees the whole transaction and a read at `commit_ts - 1`
    /// sees none of it.
    ///
    /// `commit_ts` is honoured verbatim on an oracle-backed engine
    /// ([`StorageEngine::open_with_oracle`] and the embedded variants): its
    /// seqno generator IS the oracle the timestamp was allocated from, and the
    /// generator is advanced to `commit_ts` afterwards so a follower applying
    /// a leader's timestamp never hands out an older one. An engine opened
    /// without an oracle has no relation between its seqnos and the caller's
    /// timestamps, so it allocates a fresh seqno for the batch instead; the
    /// zero timestamp (the "no timestamp" sentinel) does the same.
    ///
    /// # Errors
    ///
    /// A full endpoint rejects the whole proposal before any mutation lands.
    /// Two different operation kinds on one key inside a single proposal are
    /// rejected by the tree (`MixedOperationBatch`): the transaction layer
    /// canonicalises each key to one final operation, so this marks an
    /// upstream bug rather than silently ordering the pair.
    pub fn apply_proposal_at(&self, mutations: &[Mutation], commit_ts: u64) -> StorageResult<()> {
        // The check and the apply hold off grant changes together.
        let _access = self.access_guard(mutations);
        let (actor, mutations) = self.authorized(mutations)?;
        if let Some((command, rest)) = crate::engine::operations::unit_command(mutations)? {
            // The decision and the apply hold the issuer's lock together, so
            // the next decision about the operation reads this one's record.
            let _decision = self.operation_decisions.lock(&command.issuer());
            let decided = crate::engine::operations::decide(
                self,
                command,
                rest,
                commit_ts,
                coordinode_core::txn::operation::LogPosition::LOCAL,
                actor,
            )?;
            if let Some(refusal) = decided.refused {
                return Err(StorageError::AccessRefused(refusal));
            }
            if decided.effects.is_empty() {
                return Ok(());
            }
            let staged = self.applied_feed.stage(0, commit_ts, &decided.effects);
            self.apply_proposal_covered(&decided.effects, commit_ts, None, actor)?;
            staged.publish();
            return Ok(());
        }
        // A local commit has no log position; its subscribers follow it by
        // commit timestamp. Staged before the write lands, so a reader that
        // sees it is told the derived indexes may not hold it yet.
        let staged = self.applied_feed.stage(0, commit_ts, mutations);
        self.apply_proposal_covered(mutations, commit_ts, None, actor)?;
        #[cfg(any(test, feature = "test-faults"))]
        self.applied_feed.pause_after_write();
        staged.publish();
        Ok(())
    }

    /// Journal one committed proposal, then apply it at `commit_ts` together
    /// with its coverage marker: the write path of an engine opened with a
    /// retained journal ([`Self::open_embedded`]). The journal append is
    /// ordered and fsynced; the apply runs outside the journal lock, so
    /// proposals may reach the memtables in a different order than their
    /// indices, which is exactly what per-index coverage makes safe.
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidConfig`] when the engine has no journal; the
    /// errors of [`Self::apply_proposal_at`] otherwise. An entry that was
    /// journalled but failed to apply stays uncovered and is replayed on the
    /// next open.
    pub fn commit_journaled(&self, mutations: &[Mutation], commit_ts: u64) -> StorageResult<()> {
        self.commit_logged(mutations, commit_ts, Journal::Journal)
    }

    /// [`Self::commit_journaled`] with the journal entry taken only as far as
    /// `level` before the commit returns: a volatile level leaves its sync to
    /// the journal's flusher, a journaled commit or a table flush, whichever
    /// comes first. The commit is applied and visible either way.
    ///
    /// # Errors
    ///
    /// As [`Self::commit_journaled`].
    pub fn commit_logged(
        &self,
        mutations: &[Mutation],
        commit_ts: u64,
        level: Journal,
    ) -> StorageResult<()> {
        // Refused before the journal append, which is the write a full disk
        // would fail in; the admission is held until the write is in the
        // journal and the memtables.
        let _admitted = self.admit_write(mutations)?;
        // The check, the journal append and the apply hold off grant changes
        // together; a refused unit journals nothing, so a replay has nothing
        // of it to decide again.
        let _access = self.access_guard(mutations);
        let (actor, mutations) = self.authorized(mutations)?;
        if let Some((command, rest)) = crate::engine::operations::unit_command(mutations)? {
            // The decision, the journal append and the apply hold the
            // issuer's lock together: the journal records each decision's
            // effects in the order they were decided, and replay reproduces
            // them without deciding again.
            let _decision = self.operation_decisions.lock(&command.issuer());
            let decided = crate::engine::operations::decide(
                self,
                command,
                rest,
                commit_ts,
                coordinode_core::txn::operation::LogPosition::LOCAL,
                actor,
            )?;
            // Refused for its issuer's ownership: nothing is journaled.
            if let Some(refusal) = decided.refused {
                return Err(StorageError::AccessRefused(refusal));
            }
            if decided.effects.is_empty() {
                // The caller is answered from the record this decision read,
                // which a volatile write may have left unsynced.
                return self.sync_for(level);
            }
            return self.journal_and_apply(&decided.effects, commit_ts, level);
        }
        if mutations.iter().any(|m| matches!(m, Mutation::Command(_))) {
            // The decision, the journal append and the apply happen under one
            // lock: the journal then records each decision's effects in the
            // order they were decided, and replay reproduces them exactly.
            let _decisions = self.metadata_exclusive();
            let (effects, dictionary) = self.decide_commands(mutations, commit_ts, actor)?;
            // Nothing decided (names already bound, or a refusal) leaves the
            // state as it is, so there is nothing to journal or replay; the
            // bindings it found may still be unsynced. The namespace markers
            // the unit carried change nothing on their own.
            if effects.iter().all(|m| matches!(m, Mutation::Namespace(_))) {
                return self.sync_for(level);
            }
            self.record_created_unused(&effects)?;
            self.journal_and_apply(&effects, commit_ts, level)?;
            self.note_dictionary(dictionary);
            self.note_catalog(&effects);
            return Ok(());
        }
        self.journal_and_apply(mutations, commit_ts, level)
    }

    /// Record that the namespace a unit deciding to `effects` creates was not
    /// used yet, ahead of the unit: its creation is then never in a table
    /// without the record, whatever a crash or a purge takes. A unit that
    /// fails after it created nothing, and its id goes to the next creation,
    /// of which the record is as true.
    fn record_created_unused(&self, effects: &[Mutation]) -> StorageResult<()> {
        if self.coverage.is_none() {
            return Ok(());
        }
        let puts = effects.iter().filter_map(|effect| match effect {
            Mutation::Put {
                partition: coordinode_core::txn::proposal::PartitionId::Deployment,
                key,
                value,
            } => Some((key.as_slice(), value.as_slice())),
            _ => None,
        });
        if let Some(created) = closed_sets::created_by(puts) {
            self.system_tree(Partition::Deployment)?.insert(
                closed_sets::key(created),
                closed_sets::HeldSet::of_closed().encode()?,
                self.next_seqno(),
            );
        }
        Ok(())
    }

    /// The hold on grant changes a unit takes for its check and apply: the
    /// exclusive one for a unit that changes the grant catalog or the
    /// namespaces it grants on, the shared one for a unit acting for a
    /// principal, none otherwise.
    pub(crate) fn access_guard(&self, mutations: &[Mutation]) -> AccessHold<'_> {
        if mutations
            .iter()
            .any(|m| matches!(m, Mutation::Command(c) if c.changes_access()))
        {
            AccessHold::Exclusive(self.access_decisions.write())
        } else if coordinode_core::txn::proposal::actor_of(mutations).is_some() {
            AccessHold::Shared(self.access_decisions.read())
        } else {
            AccessHold::None
        }
    }

    /// `mutations` as they apply once their principal's grants are checked,
    /// with the principal they act for: without it, or as they are when they
    /// name none.
    ///
    /// # Errors
    ///
    /// [`StorageError::AccessRefused`] when the principal lacks a right the
    /// unit needs; a catalog read failure.
    fn authorized<'m>(
        &self,
        mutations: &'m [Mutation],
    ) -> StorageResult<(
        Option<&'m coordinode_core::access::PrincipalId>,
        &'m [Mutation],
    )> {
        crate::engine::access::check_unit(self, mutations)?
            .applying()
            .map_err(StorageError::AccessRefused)
    }

    /// Make the journal as durable as `level` promises for a commit that
    /// appended nothing: under `journal`, every entry it may have read from.
    fn sync_for(&self, level: Journal) -> StorageResult<()> {
        match (&self.oplog, level) {
            (Some(oplog), Journal::Journal) => crate::engine::oplog_journal::sync_journal(oplog),
            _ => Ok(()),
        }
    }

    /// Write node-local recovery records (index use guards and marks): never
    /// replicated, logged in this node's journal and applied at once. Under
    /// [`LocalSync::BeforeUse`] the call returns once they are durable, for a
    /// record that must survive a crash before what it guards happens; under
    /// [`LocalSync::Deferred`] the next sync covers them, for a record whose
    /// loss recovery repairs (a mark not saved leaves its guard armed, a
    /// qualification not saved is verified again). A journal append replaces
    /// the whole-tree flush such a record used to cost.
    ///
    /// # Errors
    ///
    /// The journal cannot take or sync the entry, or a write names a
    /// partition the journal cannot carry.
    pub fn commit_local(&self, writes: Vec<LocalWrite>, sync: LocalSync) -> StorageResult<()> {
        self.commit_local_in(None, writes, sync, &RecordRoom::BESIDE_PROMISES)
    }

    /// [`Self::commit_local`] of records of `namespace`'s trees beside the
    /// deployment's own.
    ///
    /// # Errors
    ///
    /// As [`Self::commit_local`]; a namespace's record without `namespace`.
    fn commit_local_in(
        &self,
        namespace: Option<NamespaceId>,
        writes: Vec<LocalWrite>,
        sync: LocalSync,
        room: &RecordRoom,
    ) -> StorageResult<()> {
        if writes.is_empty() {
            return Ok(());
        }
        // The consensus state (vote, commit and purge points) is admitted
        // neither against free space nor against the footprint: a refusal is
        // a storage error the consensus engine stops the group on, and the
        // records are a few fixed keys rewritten in place, kept for entries
        // already admitted; the journal growth they cause is still held to
        // the footprint's limit.
        let consensus = writes.iter().all(|write| match write {
            LocalWrite::Put { partition, .. } | LocalWrite::Delete { partition, .. } => {
                *partition == Partition::Raft
            }
        });
        // Any other record goes past the admission of client writes, but not
        // past the part of the reserve that retiring it needs.
        if !consensus {
            self.space.admit_free_space_recovery()?;
        }
        // Inside the footprint's recovery reserve, never past its limit. What
        // an unadmitted record grows is still held to the limit.
        let unadmitted = consensus || matches!(room.0, Room::WithinLimit);
        let _admitted = if self.footprints.is_empty() || unadmitted {
            crate::engine::footprint::Admitted::default()
        } else {
            let data = writes
                .iter()
                .map(|write| match write {
                    LocalWrite::Put { key, value, .. } => (key.len() + value.len()) as u64,
                    LocalWrite::Delete { key, .. } => key.len() as u64,
                })
                .sum();
            self.admit_footprint(
                crate::engine::footprint::footprint_of(data, writes.len()),
                crate::engine::footprint::Admit::Recovery,
            )?
        };
        if self.oplog.is_none() {
            return self.commit_member_local(namespace, writes, sync);
        }
        let mutations = writes
            .into_iter()
            .map(LocalWrite::into_mutation)
            .collect::<StorageResult<Vec<_>>>()?;
        // A record of a namespace's tree (an index guard) names the namespace
        // first; the consensus state is the deployment's and names none.
        let mutations = match mutations.iter().position(Mutation::requires_namespace) {
            None => mutations,
            Some(at) => coordinode_core::txn::proposal::in_namespace(
                namespace.ok_or(coordinode_core::txn::proposal::Unscoped { at })?,
                mutations,
            ),
        };
        let level = match sync {
            LocalSync::BeforeUse => Journal::Journal,
            LocalSync::Deferred => Journal::Cache,
        };
        let (commit_ts, _held) = self.pending_commits.obligate(|| self.next_seqno());
        // Straight to the journal, past the admission of client writes:
        // recovery records may use the space reserve a full disk leaves.
        self.journal_and_apply_as(&mutations, commit_ts, level, EntryScope::NodeLocal)
    }

    /// [`Self::commit_local`] on a store whose log is a consensus log: the
    /// records go to the member-local journal, one append (synced under
    /// [`LocalSync::BeforeUse`]) in place of a flush of every tree they
    /// touch. A store kept in memory has no journal and nothing to recover
    /// from, so its records are only written.
    fn commit_member_local(
        &self,
        namespace: Option<NamespaceId>,
        writes: Vec<LocalWrite>,
        sync: LocalSync,
    ) -> StorageResult<()> {
        // The trees the records land in: the namespace's and the system
        // set's, or the system set's alone for the deployment's records.
        let set = match namespace {
            Some(namespace) => self.namespace_set(namespace)?,
            None => Arc::clone(self.coordinator.sets().system()),
        };
        let Some(local) = &self.local_journal else {
            let engine = match namespace {
                Some(namespace) => Some(self.engine(namespace)?),
                None => None,
            };
            for write in writes {
                let (partition, key) = match &write {
                    LocalWrite::Put { partition, key, .. }
                    | LocalWrite::Delete { partition, key } => (*partition, key),
                };
                match (&write, partition.is_deployment(), &engine) {
                    (LocalWrite::Put { value, .. }, true, _) => {
                        self.system_put(partition, key, value)?;
                    }
                    (LocalWrite::Put { value, .. }, false, Some(engine)) => {
                        engine.put(partition, key, value)?;
                    }
                    (LocalWrite::Delete { .. }, false, Some(engine)) => {
                        engine.delete(partition, key)?;
                    }
                    (LocalWrite::Delete { .. }, true, _) => {
                        self.system_delete(partition, key)?;
                    }
                    (_, false, None) => {
                        return Err(StorageError::InvalidConfig(format!(
                            "a record of the {} partition names no namespace",
                            partition.name()
                        )));
                    }
                }
            }
            return Ok(());
        };
        let system = Arc::clone(self.coordinator.sets().system());
        let sets: Vec<&SetTrees> = if set.scope() == Scope::System {
            vec![&system]
        } else {
            vec![&system, &set]
        };
        let compaction = {
            // The record stays on this member: nothing reaches the log for a
            // closing entry to cover once it is written. Held until the
            // record is applied.
            let mut held = None;
            let committed = local.commit(
                crate::engine::local_journal::Targets::new(&sets),
                namespace,
                writes,
                sync,
                || {
                    let (seqno, unlogged) =
                        self.pending_commits.obligate_local(|| self.next_seqno());
                    held = Some(unlogged);
                    seqno
                },
                || self.next_seqno(),
            )?;
            drop(held);
            committed
        };
        // Written past the coordinator, so the flush monitor is told.
        self.coordinator.flush_trigger().wrote_unmeasured();
        // A compaction flushes trees and syncs: a deferred record's writer
        // must not wait on that (the consensus log's writer thread records
        // every commit point this way, and every append of the member waits
        // behind it), so a due compaction is left to the next record written
        // before use, whose writer waits on a sync already.
        use crate::engine::local_journal::Compaction;
        let compact = match (compaction, sync) {
            (Compaction::Overdue, _) | (Compaction::Due, LocalSync::BeforeUse) => true,
            (Compaction::Due, LocalSync::Deferred) | (Compaction::NotDue, _) => false,
        };
        // Not over a lost beginning: the bound would say the Raft tree holds
        // records no one has settled yet ([`Self::bind_consensus_log`]).
        if compact && !local.beginning_lost() {
            self.compact_due_local_journal(local)?;
        }
        Ok(())
    }

    /// Make every write applied here durable before an answer that promises
    /// it, such as a final operation outcome, without writing anything. A
    /// store whose log is a consensus log applies only what is durable, so
    /// for it this does nothing.
    ///
    /// # Errors
    ///
    /// The journal's sync fails, now or earlier.
    pub fn sync_applied(&self) -> StorageResult<()> {
        self.sync_for(Journal::Journal)
    }

    /// Journal `mutations` as far as `level` asks, then apply them at
    /// `commit_ts` with their coverage marker. None of them is a metadata
    /// command.
    fn journal_and_apply(
        &self,
        mutations: &[Mutation],
        commit_ts: u64,
        level: Journal,
    ) -> StorageResult<()> {
        self.journal_and_apply_as(mutations, commit_ts, level, EntryScope::Shared)
    }

    /// [`Self::journal_and_apply`] for an entry of `scope`: a node-local
    /// entry reaches the applied feed without its writes, so no subscriber
    /// derives anything from this node's recovery records.
    fn journal_and_apply_as(
        &self,
        mutations: &[Mutation],
        commit_ts: u64,
        level: Journal,
        scope: EntryScope,
    ) -> StorageResult<()> {
        let (Some(oplog), Some(coverage)) = (&self.oplog, &self.coverage) else {
            return Err(StorageError::InvalidConfig(
                "commit_journaled on an engine without a retained journal".into(),
            ));
        };
        let index = {
            let mut guard = oplog
                .lock()
                .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?;
            guard.append(mutations, commit_ts, level)?
        };
        #[cfg(test)]
        {
            let hook = self.on_journalled.lock().clone();
            if let Some(hook) = hook {
                hook(index);
            }
        }
        let mark = coverage::Mark {
            domain: Domain::Journal,
            index,
            sub: 0,
        };
        // The journal keeps the sealed DERIVED work and its inputs; the trees
        // receive the entries derived from them, under the same marker.
        let resolved =
            coordinode_core::index::derive::resolve_unit(mutations, MAX_DERIVED_EFFECTS)?;
        // Subscribers of an embedded engine follow its commits the way a
        // cluster member's follow its applied log entries, staged before the
        // write lands.
        let published: &[Mutation] = match scope {
            EntryScope::Shared => mutations,
            EntryScope::NodeLocal => &[],
        };
        let staged = self.applied_feed.stage(index, commit_ts, published);
        // The trees the entry reaches: a namespace's rows the tree of the
        // namespace their last marker names.
        let mut namespace = None;
        for mutation in resolved.iter() {
            if let Mutation::Namespace(named) = mutation {
                namespace = Some(*named);
                continue;
            }
            if let Some(partition) = mutation_partition(mutation) {
                let tree = match namespace {
                    Some(ns) if !partition.is_deployment() => TreeId::namespace(ns, partition),
                    _ => TreeId::system(partition),
                };
                coverage.note_touched(tree, index);
            }
        }
        self.apply_effects_covered(&resolved, commit_ts, Some(mark))?;
        self.note_applied(coverage, index);
        staged.publish();
        Ok(())
    }

    /// Record journal entry `index` as applied everywhere it lands, folding
    /// the accumulated markers when enough have built up. The fold runs on
    /// the committing thread unless another one is already folding.
    fn note_applied(&self, coverage: &Coverage, index: u64) {
        if coverage.mark_applied(index)
            && let Some(mut folded) = coverage.try_lock_folded()
        {
            self.fold_coverage(coverage, &mut folded, coverage::FoldScope::Touched);
        }
    }

    /// Fold every applied index below the applied prefix into the coverage
    /// base of the partition trees `scope` names, removing the markers it
    /// replaces. Returns the base now written; under [`coverage::FoldScope::All`]
    /// every tree carries it.
    fn fold_coverage(
        &self,
        coverage: &Coverage,
        folded: &mut coverage::FoldGuard<'_>,
        scope: coverage::FoldScope,
    ) -> u64 {
        let next = coverage.applied_prefix();
        let from = folded.folded();
        if next <= from && scope == coverage::FoldScope::Touched {
            return from;
        }
        // Above every marker below `next`: each of those entries drew its
        // commit_ts from this generator before it was applied.
        let at = self.next_seqno();
        for (id, tree) in &self.coordinator.trees() {
            let id = *id;
            let based = coverage.based(id);
            // A tree no entry since the last fold reached holds no marker
            // there; skipping it leaves its old base, which a later fold of
            // every tree (before a purge or a checkpoint) brings up. Replay
            // stays exact either way: a marker or a base covers each entry
            // that reached the tree.
            let due = match scope {
                coverage::FoldScope::Touched => coverage.touched_since(id, from),
                coverage::FoldScope::All => true,
            };
            if !due || based >= next {
                continue;
            }
            let payload = coverage.journal_payload(id);
            coverage::write_fold(tree, Domain::Journal, based, next, &payload, at);
            coverage.note_based(id, next);
        }
        // A fold can land in a memtable a rotation just emptied.
        self.coordinator.flush_trigger().wrote_unmeasured();
        #[cfg(feature = "columnar")]
        for ((namespace, table_id), markers) in coverage.take_table_markers_below(next) {
            // A dropped table, or a dropped namespace, took its markers with
            // it.
            if let Some(tree) = self
                .coordinator
                .sets()
                .namespace(namespace)
                .and_then(|set| set.columnar()?.get(&table_id))
            {
                let markers = markers.into_iter().map(|index| (index, 0));
                coverage::write_table_fold(&tree, Domain::Journal, next, &[], markers, at);
            }
        }
        folded.set_folded(next);
        next
    }

    /// `actor` is the principal the unit acts for, its grants already
    /// checked: a command it carries is decided on its behalf.
    ///
    /// Returns why the unit was left out, when it was: on the log's path a
    /// command of a namespace dropped ahead of it has nothing to be decided
    /// against, and a change of the mutable catalog ordered below the last
    /// accepted one would lie hidden under it. Either way the whole unit
    /// applies as skipped, on every replay alike, only its skip mark landing
    /// under `cover`.
    fn apply_proposal_covered(
        &self,
        mutations: &[Mutation],
        commit_ts: u64,
        cover: Option<coverage::Mark>,
        actor: Option<&coordinode_core::access::PrincipalId>,
    ) -> StorageResult<Option<coordinode_core::txn::proposal::UnitSkip>> {
        use coordinode_core::txn::proposal::UnitSkip;
        // DERIVED entries are derived from the unit itself and land in the
        // same batch, under the same coverage marker, as the data they index.
        let mutations =
            coordinode_core::index::derive::resolve_unit(mutations, MAX_DERIVED_EFFECTS)?;
        let mutations = mutations.as_ref();
        if mutations.iter().any(|m| matches!(m, Mutation::Command(_))) {
            let _decisions = self.metadata_exclusive();
            let (mut effects, dictionary) = match self.decide_commands(mutations, commit_ts, actor)
            {
                Ok(decided) => decided,
                Err(
                    e
                    @ (StorageError::UnknownNamespace { .. } | StorageError::CatalogBehind { .. }),
                ) => {
                    let Some(mark) = cover.filter(|m| m.domain == coverage::Domain::Raft) else {
                        return Err(e);
                    };
                    let skip = match e {
                        StorageError::UnknownNamespace { namespace } => {
                            UnitSkip::NamespaceDropped(namespace)
                        }
                        _ => UnitSkip::CatalogBehind,
                    };
                    let skipped = [Mutation::Put {
                        partition: coordinode_core::txn::proposal::PartitionId::Deployment,
                        key: crate::engine::operations::skipped_unit_key(
                            coordinode_core::txn::operation::LogPosition {
                                index: mark.index,
                                sub: mark.sub,
                            },
                        ),
                        // Why, so an entry applied again where the mark is
                        // held answers alike.
                        value: crate::engine::operations::skip_mark_value(skip),
                    }];
                    self.apply_effects_covered(&skipped, commit_ts, cover)?;
                    return Ok(Some(skip));
                }
                Err(e) => return Err(e),
            };
            if cover.is_some_and(|m| m.domain == coverage::Domain::Raft) {
                effects.extend(self.opening_effects(&effects)?);
            }
            self.apply_effects_covered(&effects, commit_ts, cover)?;
            self.note_dictionary(dictionary);
            self.note_catalog(&effects);
            return Ok(None);
        }
        self.apply_effects_covered(mutations, commit_ts, cover)?;
        Ok(None)
    }

    /// Apply `mutations`, none of them a metadata command, as one batch at
    /// `commit_ts` together with `cover`.
    ///
    /// The rows of a namespace the catalog does not hold live (dropped while
    /// the unit was on its way) are left out, and the rest applies: nothing
    /// of that namespace is kept to observe them by, and a replay of the
    /// unit leaves out the same rows.
    fn apply_effects_covered(
        &self,
        mutations: &[Mutation],
        commit_ts: u64,
        cover: Option<coverage::Mark>,
    ) -> StorageResult<()> {
        if mutations.is_empty() {
            return Ok(());
        }
        let mut batch = WriteBatch::for_deployment(self, mutations.len());
        #[cfg(feature = "columnar")]
        let mut tables = table_rows::TableRows::default();
        let mut named = false;
        // The rows after the last marker are of a namespace no longer live.
        let mut gone = false;
        for (at, mutation) in mutations.iter().enumerate() {
            if mutation.requires_namespace() {
                if !named {
                    return Err(coordinode_core::txn::proposal::Unscoped { at }.into());
                }
                if gone {
                    continue;
                }
            }
            match mutation {
                Mutation::Put {
                    partition,
                    key,
                    value,
                } => {
                    #[cfg(feature = "columnar")]
                    if *partition == coordinode_core::txn::proposal::PartitionId::Schema {
                        tables.catalog_write(key, value);
                    }
                    batch.stage_put(Partition::from(*partition), key, value);
                }
                Mutation::Delete { partition, key } => {
                    batch.stage_delete(Partition::from(*partition), key);
                }
                Mutation::Merge {
                    partition,
                    key,
                    operand,
                } => batch.stage_merge(Partition::from(*partition), key, operand),
                Mutation::RemoveRange {
                    partition,
                    start,
                    end,
                } => batch.stage_remove_range(Partition::from(*partition), start, end),
                Mutation::Command(_) => {
                    return Err(StorageError::InvalidConfig(
                        "a metadata command reached the write batch undecided".into(),
                    ));
                }
                Mutation::Derive(_) => {
                    return Err(StorageError::InvalidConfig(
                        "derived index work reached the write batch unresolved".into(),
                    ));
                }
                Mutation::Operation(_) => {
                    return Err(StorageError::InvalidConfig(
                        "an operation command reached the write batch undecided".into(),
                    ));
                }
                // The unit's grants are checked, and the principal left out,
                // before anything is written: a principal here was never
                // checked, and its writes are refused rather than written.
                Mutation::Actor(_) => {
                    return Err(StorageError::InvalidConfig(
                        "an acting principal reached the write batch unauthorized".into(),
                    ));
                }
                // What the unit's rows mean for the change feed; it writes
                // nothing of its own.
                Mutation::Effects(_) => {}
                #[cfg(feature = "columnar")]
                Mutation::TableRow {
                    tree,
                    label,
                    key,
                    value,
                } => tables.push((tree, *label), key, value),
                #[cfg(not(feature = "columnar"))]
                Mutation::TableRow { tree, .. } => {
                    return Err(StorageError::InvalidConfig(format!(
                        "a row of the STORAGE COLUMNAR table {tree} reached a build without \
                         columnar support"
                    )));
                }
                // The rows after it are of this namespace.
                Mutation::Namespace(namespace) => {
                    named = true;
                    #[cfg(feature = "columnar")]
                    tables.write_to(*namespace);
                    gone = match self.namespace_set(*namespace) {
                        Ok(set) => {
                            batch.write_to(set)?;
                            false
                        }
                        Err(StorageError::UnknownNamespace { .. }) => {
                            tracing::debug!(
                                %namespace,
                                "rows of a namespace no longer live are left out"
                            );
                            true
                        }
                        Err(e) => return Err(e),
                    };
                }
            }
        }
        let seqno = match (&self.oracle, commit_ts) {
            (Some(_), ts) if ts > 0 => ts,
            _ => self.next_seqno(),
        };
        // Before the partitions, whose marker says the entry is held here.
        #[cfg(feature = "columnar")]
        let declared = tables.apply(self, seqno, cover)?;
        batch.commit_covered(seqno, cover)?;
        #[cfg(feature = "columnar")]
        for table in declared {
            table.landed()?;
        }
        if let Some(oracle) = &self.oracle {
            oracle.advance_to(coordinode_core::txn::timestamp::Timestamp::from_raw(seqno));
            // The commit path is the retention window's clock tick: with the
            // oracle moved past this commit the window floor moves too, so a
            // compaction that follows sees the current horizon without a
            // background timer. One uncontended lock per proposal.
            self.coordinator.advance_gc_watermark();
        }
        // Only now does the engine's read point include `seqno` (an entry
        // applied on a follower can carry a commit timestamp ahead of its
        // clock): invalidated earlier, a read in between would cache the
        // values this commit replaced.
        batch.forget_cached();
        Ok(())
    }
}

impl StorageEngine {
    /// The most bytes one scan of `part` opened now holds besides the records
    /// it hands out, when none of its records is longer than
    /// `longest_record` key and value bytes. A caller charging its memory
    /// reserves it before it opens the scan and keeps it until the scan is
    /// dropped; the tree's runs are read now, so it is taken again for each
    /// scan.
    ///
    /// # Errors
    ///
    /// The partition's tree is not open.
    pub fn scan_hold_bytes(&self, part: Partition, longest_record: u64) -> StorageResult<u64> {
        let (fixed, per_record_byte) = scan_hold_terms(self.tree(part)?);
        // Runs are bounded by the tree's levels, a record by the engine's
        // key and value limits: far below u64::MAX.
        Ok(fixed + per_record_byte * longest_record)
    }

    /// For a scan of `part` given `room` bytes in all: what the scan holds
    /// and the longest record it can then still hand over a copy of, the
    /// two together within `room`. `None` when `room` does not cover the
    /// scan with a record of one byte.
    ///
    /// # Errors
    ///
    /// The partition's tree is not open.
    pub fn scan_room(&self, part: Partition, room: u64) -> StorageResult<Option<(u64, u64)>> {
        let (fixed, per_record_byte) = scan_hold_terms(self.tree(part)?);
        // The scan holds `per_record_byte` bytes per byte of the record, and
        // the copy handed over one more.
        let longest = room
            .checked_sub(fixed)
            .map_or(0, |left| left / (per_record_byte + 1));
        Ok((longest > 0).then(|| (fixed + per_record_byte * longest, longest)))
    }

    /// Physically reset a partition to empty: install a fresh empty version and
    /// delete every obsolete table / blob file WITHOUT reading their blocks.
    ///
    /// Unlike a [`remove_range`](Self::remove_range) over the full range, whose
    /// tables a compaction later reclaims, `clear` never touches block
    /// contents and leaves no tombstone. That distinction is load-bearing for repair: when
    /// a partition is being rebuilt because one of its SSTs is corrupt, a
    /// compaction would re-read (and trip on) the very block we are discarding.
    /// Use this before reinstalling a known-good base.
    pub fn clear_partition(&self, part: Partition) -> StorageResult<()> {
        let tree = self.tree(part)?;
        // A repair of its own: refused while another one runs, and ready
        // again only when the clear succeeded. Under a durable intent, so a
        // clear that failed part way, or a crash in it, leaves the partition
        // owed a repair, also after a reopen.
        self.clear_partition_with(part, tree, || Ok(()))
    }

    /// [`Self::clear_partition`] running `cleared` right after the tree is
    /// cleared, before the repair finishes: where a test fails it there.
    pub(crate) fn clear_partition_with(
        &self,
        part: Partition,
        tree: &lsm_tree::AnyTree,
        cleared: impl FnOnce() -> StorageResult<()>,
    ) -> StorageResult<()> {
        // A Schema tree's own records (the deployment's routes and member
        // records, a namespace's records of this node about its indexes) are
        // the store's, not the partition's data: read under the repair, kept
        // in its intent, and put back after the clear.
        let id = self.tree_id(part);
        let repair = self.enter_repair(id)?;
        let kept = if matches!(part, Partition::Schema | Partition::Deployment) {
            self.node_local_rows(part)?
        } else {
            Rows::new()
        };
        self.record_kept(id, &kept)?;
        self.clear_partition_tree(part, tree)?;
        cleared()?;
        for (key, value) in &kept {
            self.put_stored(part, key, value)?;
        }
        self.flush_memtables_in_order(tree)?;
        self.finish_rebuild(repair)
    }

    /// The clear a rebuild holding the partition's repair makes of its tree.
    pub(crate) fn clear_partition_tree(
        &self,
        part: Partition,
        tree: &lsm_tree::AnyTree,
    ) -> StorageResult<()> {
        tree.clear()?;
        self.partition_tree_replaced(part, tree)
    }

    /// What a rebuild holding the partition's repair owes once its tree's
    /// whole content is gone or replaced.
    pub(crate) fn partition_tree_replaced(
        &self,
        part: Partition,
        tree: &lsm_tree::AnyTree,
    ) -> StorageResult<()> {
        // The installations of the index tree outlive its entries: one handed
        // out before the clear is never handed out again.
        if let Some(installations) = self.installations_of(part) {
            installations.rewrite(tree, self.next_seqno())?;
        }
        let id = self.tree_id(part);
        self.write_taps.replaced(id);
        if let Some(cache) = &self.tiered_cache {
            cache.clear_partition(id);
        }
        Ok(())
    }

    /// Count one more property delta written to `node_key` and return the
    /// run it makes since the key's last whole write.
    pub fn note_node_delta(&self, node_key: &[u8]) -> u32 {
        // A hint only: an engine bound to no namespace writes no node.
        self.set().map_or(0, |set| set.note_node_delta(node_key))
    }

    /// The property deltas written to `node_key` since its last whole write.
    pub fn node_delta_run(&self, node_key: &[u8]) -> u32 {
        self.set().map_or(0, |set| set.node_delta_run(node_key))
    }

    /// `node_key` was written whole: its run of deltas is over.
    pub fn note_node_whole_write(&self, node_key: &[u8]) {
        if let Ok(set) = self.set() {
            set.note_node_whole_write(node_key);
        }
    }

    /// Check if a key exists in the given partition.
    pub fn contains_key(&self, part: Partition, key: &[u8]) -> StorageResult<bool> {
        let tree = self.tree(part)?;
        let mut buf = Vec::new();
        let Some(stored) = self.stored_key(part, key, &mut buf) else {
            return Ok(false);
        };
        let value = tree.get(stored, self.coordinator.current_seqno())?;
        Ok(value.is_some())
    }

    /// Force a major compaction on the named partition tree.
    ///
    /// Drives the lsm-tree compactor to push all SSTs down to the
    /// bottom level. Under multi-endpoint per-LSM-level routing this
    /// physically moves data from the upper-level (hot-tier) endpoints
    /// to the bottom-level (cold-tier) endpoint — the underlying
    /// mechanism behind cascade eviction.
    ///
    /// Blocks the caller until compaction finishes. Intended for
    /// operator-driven maintenance, capacity-pressure cascade eviction,
    /// and end-to-end tests; not used on the steady-state write path.
    pub fn major_compact(&self, part: Partition) -> StorageResult<()> {
        let tree = self.tree(part)?;
        // Under a hard limit the compaction's output takes only the room
        // left beside what is held and promised: the journal the tables
        // already cover goes first, so a full store can still compact.
        if !self.footprints.is_empty() {
            self.reclaim_footprint();
        }
        // Target table size of 64 MiB is the lsm-tree default — picked
        // here explicitly so the major compaction's output SST size is
        // independent of any per-partition tuning we may layer on later.
        //
        // `seqno_threshold` is the GC watermark: everything BELOW it may be
        // folded, collected and have its seqno zeroed. Passing `SeqNo::MAX`
        // means the opposite of "keep everything": it collects every
        // superseded version whatever the retention policy says, zeroes the
        // bottommost seqnos, and records a retention floor at the
        // compaction's install seqno that refuses every snapshot at or below
        // it after a reopen.
        //
        // What "as much as is legitimate" means depends on whether the engine
        // owes anyone a time-travel contract; see
        // `GcWatermarkController::maintenance_compaction_threshold`.
        let threshold = self.coordinator.maintenance_compaction_threshold_for(part);
        let _maintenance = crate::engine::footprint::MaintenanceScope::enter();
        tree.major_compact(64 * 1024 * 1024, threshold)
            .map_err(|e| StorageError::Io(format!("major compact {}: {e}", part.name())))?;
        Ok(())
    }

    /// [`persist`](Deployment::persist) for one partition: every write to
    /// `part` made before the call is durable when it returns. For state
    /// that has no journal behind it, such as a Raft vote.
    ///
    /// # Errors
    ///
    /// The partition does not exist or its flush fails.
    pub fn persist_partition(&self, part: Partition) -> StorageResult<()> {
        self.write_out(self.tree_id(part), self.tree(part)?)
    }
}

impl Deployment {
    /// The invariant-claim table shared by every attempt on this engine.
    ///
    /// Shared rather than per-transaction: a condition is only protected if
    /// the attempt that would break it consults the same table.
    pub fn claim_registry(&self) -> &Arc<crate::engine::claims::ClaimRegistry> {
        &self.claim_registry
    }

    /// The commits admitted on this node and not yet applied.
    ///
    /// A writer registers its scope here before it validates, so no interval
    /// exists in which another writer sees neither its effect nor the
    /// obligation to account for it. A reader consults the same table to know
    /// whether a snapshot is complete.
    pub fn pending_commits(&self) -> &Arc<crate::engine::pending::PendingCommits> {
        &self.pending_commits
    }

    /// The schema generation as it stands now. An attempt reads this once and
    /// stamps it on every claim it makes.
    pub fn schema_generation(&self) -> u64 {
        self.schema_generation
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Record that a schema definition changed, so that predicates evaluated
    /// before the change stop counting as evidence about the graph after it.
    ///
    /// Called when the change lands, not when it is staged: a definition that
    /// never commits never invalidated anything.
    pub fn note_schema_change(&self) {
        self.schema_generation
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// The shard whose node rows this engine holds.
    pub fn node_shard(&self) -> u16 {
        self.node_shard.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Tell the engine which shard's node rows it holds.
    ///
    /// Called by the handle above once it is constructed; the configured value
    /// stands until then.
    pub fn set_node_shard(&self, shard: u16) {
        self.node_shard
            .store(shard, std::sync::atomic::Ordering::Release);
    }

    /// Trigger a cascade eviction for the named endpoint.
    ///
    /// For each non-Schema partition whose persisted routing references
    /// `endpoint_id`, fire a major compaction on its tree, and on every
    /// `STORAGE COLUMNAR` table's tree when the node partition's routing
    /// does: a table lands where the node partition does. Major
    /// compaction pushes SSTs down through the LSM level hierarchy,
    /// and because per-LSM-level routing places the bottom levels on
    /// cooler endpoints, the net effect is to move data off the
    /// saturated endpoint and onto its next-cooler neighbour.
    ///
    /// This is the **mechanism** consumed by the capacity-tracking
    /// layer (the auto-trigger at 95% of `hard_limit_bytes`); the
    /// caller wires the detection loop.
    ///
    /// Returns `Ok(report)` with the number of trees compacted, even
    /// when zero (the named endpoint may hold no data of any tree).
    pub fn cascade_evict_endpoint(&self, endpoint_id: &str) -> StorageResult<CascadeReport> {
        run_cascade_evict(
            &self.endpoints,
            self.coordinator.sets(),
            self.coordinator.seqno_generator(),
            &|part| self.coordinator.maintenance_compaction_threshold_for(part),
            endpoint_id,
        )
    }

    /// Flushes the active memtable of every partition tree to an SST file.
    /// SST files are written atomically (atomic rename), so this provides
    /// crash safety without requiring a separate WAL fsync.
    ///
    /// When a standalone WAL is active, a WAL checkpoint (rotation) is
    /// performed after the SST flush.  This keeps the WAL small: all data
    /// that was in the WAL is now in SST, so the journal can be truncated.
    ///
    /// # Errors
    ///
    /// A flush, barrier or device flush failure. On an endpoint with a hard
    /// limit, [`StorageError::CapacityExhausted`] also when what is left
    /// under the limit is the room the store needs to open again and the
    /// journal holds what was not flushed.
    pub fn persist(&self) -> StorageResult<()> {
        for (id, tree) in self.coordinator.trees() {
            self.persist_memtables_in_order(Some(id), &tree, true)?;
        }
        self.persist_columnar_and_devices()
    }

    /// The scope of a write to tables that can wait where a journal holds the
    /// same records: it leaves the store's next open its room. None for a
    /// store without such a journal, which has them nowhere else and may use
    /// the whole limit. The scope is this thread's alone.
    fn leaving_room_to_open(&self) -> Option<crate::engine::footprint::LeavingRoomToOpen> {
        self.flushes_release_journal
            .load(std::sync::atomic::Ordering::Acquire)
            .then(crate::engine::footprint::LeavingRoomToOpen::enter)
    }

    /// [`Self::write_memtables_in_order`], leaving the next open its room
    /// ([`Self::leaving_room_to_open`]) and, while `partition` names a tree
    /// under repair, admitted writes theirs
    /// ([`RepairMarks::beside_promises`]). `None` for a table's tree, whose
    /// rebuild is not among those marks.
    fn persist_memtables_in_order<T: AbstractTree + ?Sized>(
        &self,
        partition: Option<TreeId>,
        tree: &T,
        barrier: bool,
    ) -> StorageResult<()> {
        let _leaving = self.leaving_room_to_open();
        self.write_memtables_in_order(tree, barrier, || {
            partition.and_then(|id| RepairMarks::beside_promises(&self.repairs, id))
        })
    }

    /// [`Self::persist`] for a member that stops: the same writes and the
    /// same durability, with the trees' barriers run side by side, at most
    /// a fixed number at once whatever the number of namespaces.
    /// Each tree's tables are written one tree after another, then the
    /// barriers, which sync one tree's tables and manifest each, independent
    /// of the others, wait on their syncs together rather than in turn, so
    /// syncs a file system can complete together are not queued behind each
    /// other. Every barrier started ends before this returns and the first
    /// failure is returned; the device caches are flushed after the barriers
    /// succeed. Only the stop takes the threads this needs, which only wait
    /// on their syncs: an ordinary persist runs its barriers in turn.
    ///
    /// # Errors
    ///
    /// As [`Self::persist`]: what is refused for room stays in the journal.
    pub fn persist_at_stop(&self) -> StorageResult<()> {
        let trees = self.coordinator.trees();
        for (id, tree) in &trees {
            self.persist_memtables_in_order(Some(*id), tree, false)?;
        }
        barriers_side_by_side(&trees, TREE_BARRIER_THREADS, |(id, tree)| {
            // On the thread that runs the barrier: its manifest write is
            // growth the journal stands in for, as the tables' was, beside
            // the same promises.
            let _leaving = self.leaving_room_to_open();
            let _beside = RepairMarks::beside_promises(&self.repairs, *id);
            tree.persist_flushes().map_err(StorageError::from)
        })?;
        self.persist_columnar_and_devices()
    }

    /// Start no compaction from now on, without waiting for those the workers
    /// already took, which run to their end: for a server whose engine closes
    /// at the end of its stop, so the stop's flushes share the disk only with
    /// those. Backpressure is judged no more after it, so new commands are no
    /// longer taken by then; those admitted and the log's apply still write.
    pub fn stop_starting_compactions(&self) {
        if let Some(scheduler) = &self.compaction_scheduler {
            scheduler.stop_starting();
        }
    }

    /// The tail of a persist: the columnar tables, then the device caches.
    fn persist_columnar_and_devices(&self) -> StorageResult<()> {
        // A table dropped meanwhile has nothing left to persist.
        #[cfg(feature = "columnar")]
        for set in self.coordinator.sets().namespace_sets() {
            self.flush_tables_of(&set)?;
        }
        // Once per device, not once per tree: every tree lies under the
        // endpoints.
        self.sync_endpoint_devices()?;
        // The retained oplog journal is NOT truncated on flush — it must survive
        // for WAL-replay-repair, and crash recovery skips the entries each
        // partition's coverage record already holds (see `open_embedded`).
        Ok(())
    }

    /// Flush every partition tree's memtables, durably: the flushes in
    /// order, then each endpoint's device caches once.
    ///
    /// # Errors
    ///
    /// A flush or device flush failure.
    pub(crate) fn flush_partition_trees(&self) -> StorageResult<()> {
        for (_, tree) in self.coordinator.trees() {
            self.flush_memtables_in_order(&tree)?;
        }
        self.sync_endpoint_devices()
    }

    /// Make durable what the trees synced only in order: flush the device
    /// caches under every endpoint, once each. Nothing to do unless the trees
    /// sync with barriers; under a full sync each flush is durable already.
    fn sync_endpoint_devices(&self) -> StorageResult<()> {
        if self.tree_sync != lsm_tree::fs::SyncMode::Barrier {
            return Ok(());
        }
        for endpoint in &self.endpoints {
            self.fs.sync_device(&endpoint.path).map_err(|e| {
                StorageError::Io(format!(
                    "flush the device caches under {:?}: {e}",
                    endpoint.path
                ))
            })?;
        }
        Ok(())
    }

    /// Write `tree`'s memtables to tables, the journal synced first: the
    /// memtables are sealed, then every journal entry they can hold (each
    /// was appended before it was applied) is made durable, and only then
    /// are the tables written. A table never holds an effect of an entry a
    /// crash could still take from the journal, so a crash loses whole
    /// entries from the end of the log and never part of one.
    ///
    /// The tables are durable when this returns, on every device the tree
    /// lies on: what releases a journal or promises a write relies on it.
    pub(crate) fn flush_memtables<T: AbstractTree + ?Sized>(&self, tree: &T) -> StorageResult<()> {
        self.flush_memtables_in_order(tree)?;
        self.sync_tree_devices(tree)
    }

    /// [`Self::flush_memtables`] of tree `id` for whoever does not repair it:
    /// while it is under repair, what is written takes only the room admitted
    /// writes leave ([`RepairMarks::beside_promises`]).
    fn write_out(&self, id: TreeId, tree: &lsm_tree::AnyTree) -> StorageResult<()> {
        self.write_memtables_in_order(tree, true, || {
            RepairMarks::beside_promises(&self.repairs, id)
        })?;
        self.sync_tree_devices(tree)
    }

    /// Make durable what `tree` synced only in order: flush the device
    /// caches under it. Nothing to do under a full sync.
    fn sync_tree_devices<T: AbstractTree + ?Sized>(&self, tree: &T) -> StorageResult<()> {
        if self.tree_sync == lsm_tree::fs::SyncMode::Barrier {
            tree.sync_devices()?;
        }
        Ok(())
    }

    /// [`Self::flush_memtables`] without the device flush: the tables are
    /// synced in the trees' mode, durable under a full sync, ordered under a
    /// barrier until [`Self::sync_endpoint_devices`].
    fn flush_memtables_in_order<T: AbstractTree + ?Sized>(&self, tree: &T) -> StorageResult<()> {
        self.write_memtables_in_order(tree, true, || None)
    }

    /// [`Self::flush_memtables_in_order`], with its barrier under the flush
    /// lock when `barrier`, or without it for a caller that runs the
    /// barriers itself ([`Self::persist_at_stop`]).
    ///
    /// `beside_promises` gives the scope of a write that must leave admitted
    /// writes their room. It is asked under the flush lock once the newest
    /// memtable to write is chosen: a repair that begins later writes only
    /// newer ones.
    fn write_memtables_in_order<T: AbstractTree + ?Sized>(
        &self,
        tree: &T,
        barrier: bool,
        beside_promises: impl FnOnce() -> Option<crate::engine::footprint::MaintenanceScope>,
    ) -> StorageResult<()> {
        let lock = tree.get_flush_lock();
        // The newest memtable this persist writes, sealed before the journal
        // sync below covers it. A writer may seal a newer one meanwhile (the
        // write path seals without the flush lock); its entries may be
        // journaled after the sync, so it waits for the next flush.
        let sealed_before = tree.seal_active_memtable(u64::MAX);
        let through = tree.seal_active_memtable(1);
        if through != sealed_before {
            // A memtable was sealed between the two looks: by this persist,
            // or by a writer it then writes out.
            self.memtable_flushes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(oplog) = &self.oplog {
            crate::engine::oplog_journal::sync_journal(oplog)?;
        }
        if let Some(local) = &self.local_journal {
            local.sync()?;
        }
        // After the syncs: the journals write in the room they were promised.
        let _beside = beside_promises();
        if let Some(through) = through {
            // In portions, the oldest sealed memtables that fit the room on
            // the endpoint level 0 lands on: a set larger than that room
            // still reaches tables, one portion after another. Every portion
            // writes at least one memtable or fails, so this ends.
            let mut flushed = false;
            let portions = (|| -> StorageResult<()> {
                loop {
                    let room = crate::engine::flush::flush_room(&self.footprints, tree);
                    let written = match tree.flush_oldest_within(&lock, 0, room, through) {
                        Ok(written) => written,
                        Err(e) => {
                            let e = StorageError::from(e);
                            if !e.is_out_of_room() {
                                return Err(e);
                            }
                            self.make_room_for_flush(tree)?;
                            // The oldest memtable alone, the least a flush
                            // can write.
                            tree.flush_oldest_within(&lock, 0, 0, through)
                                .map_err(|e| self.refused_flush(tree, e.into()))?
                        }
                    };
                    if written.is_none() {
                        return Ok(());
                    }
                    flushed = true;
                }
            })();
            if flushed {
                // A new table may need compacting, also when a later portion
                // then failed: compacting it may be what gives the room back.
                self.compaction_wake.notify();
            }
            portions?;
        }
        if barrier {
            // The barrier: this flush and every one the flush workers left
            // unsynced reach the manifest before a caller drops the journal
            // they hold or promises a write. A tree whose flushes are synced
            // has nothing pending.
            tree.persist_flushes()?;
        }
        Ok(())
    }

    /// A flush of `tree` was refused for room on the endpoint its level-0
    /// tables land on: when that endpoint evicts by cascade, move data off it
    /// now, at whatever fill, since the flush cannot wait for the 95% mark.
    /// An endpoint that only refuses is left as it is.
    fn make_room_for_flush<T: AbstractTree + ?Sized>(&self, tree: &T) -> StorageResult<()> {
        let (folder, _) = tree.tree_config().tables_folder_for_level(0);
        let Some(footprint) = self.footprints.for_path(&folder) else {
            return Ok(());
        };
        let evicts = self.endpoints.iter().any(|endpoint| {
            endpoint.id == footprint.id()
                && endpoint.hard_limit_strategy
                    == crate::engine::config::HardLimitStrategy::CascadeEvict
        });
        if evicts {
            self.cascade_evict_endpoint(footprint.id())?;
        }
        Ok(())
    }

    /// A flush of `tree`'s oldest memtable refused for room even after
    /// [`Self::make_room_for_flush`]: the typed refusal naming the endpoint
    /// level 0 lands on, or `error` as it came when no hard limit refused it.
    fn refused_flush<T: AbstractTree + ?Sized>(
        &self,
        tree: &T,
        error: StorageError,
    ) -> StorageError {
        if !error.is_out_of_room() {
            return error;
        }
        let (folder, _) = tree.tree_config().tables_folder_for_level(0);
        match self.footprints.for_path(&folder) {
            Some(footprint) => StorageError::CapacityExhausted {
                endpoint_id: footprint.id().to_string(),
                used_bytes: footprint.charged(),
                hard_limit_bytes: footprint.limit(),
            },
            None => error,
        }
    }

    /// Journal a proposal without applying it, leaving the journal as its
    /// only copy. Returns `Some(index)` if a record was written, `None` when
    /// no journal is configured.
    #[cfg(test)]
    pub(crate) fn oplog_append(
        &self,
        mutations: &[Mutation],
        commit_ts: u64,
    ) -> StorageResult<Option<u64>> {
        match &self.oplog {
            None => Ok(None),
            Some(oplog) => {
                let mut guard = oplog
                    .lock()
                    .map_err(|_| StorageError::Io("oplog journal mutex poisoned".into()))?;
                let index = guard.append(mutations, commit_ts, Journal::Journal)?;
                Ok(Some(index))
            }
        }
    }

    /// Where `crash` now cuts the journal's active segment: its path and the
    /// length it is left at. `None` when the cut would take nothing. For
    /// crash tests, which cut the file there once the engine is gone.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn journal_crash_point(&self, crash: CrashKind) -> Option<(PathBuf, u64)> {
        let guard = self.journal_in_use()?.lock().ok()?;
        match crash {
            CrashKind::PowerCut => guard.power_cut_point(),
            CrashKind::Kill => guard.kill_point(),
        }
    }

    /// Fail the journal's sync, as a disk that refused it would: from here
    /// on the journal takes no write and no table is flushed until the store
    /// is reopened. For fault tests.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn fail_journal_syncs(&self) {
        if let Some(mut guard) = self
            .journal_in_use()
            .and_then(|journal| journal.lock().ok())
        {
            let through = guard.next_index();
            // The error is the point: the journal records the failure.
            let failed = guard.note_sync(through, Err(StorageError::Io("injected".into())));
            debug_assert!(failed.is_err());
        }
    }

    /// Show `partition`'s tree holding its group's log only below `next`,
    /// its rows left as they are: what a power cut that lost the tree's
    /// newer applies and kept another tree's leaves. For fault tests.
    ///
    /// # Errors
    ///
    /// The tree is not open, or the record cannot be made durable.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn lose_raft_coverage(&self, tree: TreeId, next: u64) -> StorageResult<()> {
        let tree = self.tree_of(tree)?;
        coverage::write_fold(&tree, Domain::Raft, 0, next, &[], self.next_seqno());
        self.flush_memtables(&tree)
    }

    /// Run `hook` once, in the next [`Self::pin_new_snapshot`], after its
    /// choice is pinned: what happens between a read choosing its snapshot
    /// and reading there. `None` removes it. For tests of a read's retention.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn set_snapshot_pinned_hook(&self, hook: Option<Box<dyn FnMut() + Send>>) {
        *self.on_snapshot_pinned.lock() = hook;
    }

    /// Run `hook` in the next fixed cuts of this store's own journal once the
    /// continuation's start is read and the view's bound pinned, before the
    /// join's end is: a write it makes lands inside the join. `None` removes
    /// it. The hook must not set another. For tests of the join.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn set_cut_bound_hook(&self, hook: Option<Box<dyn FnMut() + Send>>) {
        *self.on_cut_bound.lock() = hook;
    }

    /// Run `hook` once a table's rebuild from a checkpoint has cleared the
    /// live tree, before its history goes back in, or once a rebuild of the
    /// deployment's records has replaced them. For tests of what is seen of a
    /// rebuild under way.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn set_rebuild_cleared_hook(&self, hook: Option<Box<dyn FnMut() + Send>>) {
        *self.on_rebuild_cleared.lock() = hook;
    }

    /// Run `hook` each time a rebuilt tree or table is on disk, before it is
    /// read back and put in use. For tests that damage the result.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn set_rebuilt_hook(&self, hook: Option<Box<dyn FnMut() + Send>>) {
        *self.on_rebuilt.lock() = hook;
    }

    /// Run `hook` each time a repair of payloads or exact vectors has read
    /// what they are made from and given every row, before the new tree takes
    /// the old one's place. For tests of the writes that go on meanwhile.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn set_content_given_hook(&self, hook: Option<Box<dyn FnMut() + Send>>) {
        *self.on_content_given.lock() = hook;
    }

    /// Record the catalog work every thread does from now on, forgetting what
    /// was recorded. For tests that bound it.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn trace_catalog(&self) {
        self.catalog_trace.start();
    }

    /// The catalog work since [`Self::trace_catalog`]; recording ends.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn take_catalog_trace(&self) -> crate::engine::catalog_trace::CatalogWork {
        self.catalog_trace.take()
    }

    /// How often this engine has read node records so far, and how many. For
    /// tests that bound what a statement reads.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn node_reads(&self) -> crate::engine::node_reads::NodeReads {
        self.node_reads.so_far()
    }

    /// Run `hook` once a transaction whose drop of a table committed has
    /// removed the table's tree, before it lets the set of trees go. For
    /// tests of what a capture sees of a drop under way.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn set_table_dropped_hook(&self, hook: Option<Box<dyn FnMut() + Send>>) {
        *self.on_table_dropped.lock() = hook;
    }

    /// Run `hook` once each `STORAGE COLUMNAR` row has landed in its tree.
    /// For tests of what a capture sees of a statement writing several.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn set_columnar_row_hook(&self, hook: Option<Box<dyn FnMut() + Send>>) {
        *self.on_columnar_row.lock() = hook;
    }

    /// Tell `hook` of each flush of a partition's tree a background worker
    /// ends, landed or refused. For tests of what such a flush takes.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn on_background_flush(&self, hook: crate::engine::flush::FlushEnded) {
        if let Some(manager) = &self.flush_manager {
            manager.on_ended(hook);
        }
    }

    /// Run `hook` once an install has put a snapshot's rows in a table's
    /// tree, before it writes anything more to it. For tests of a member
    /// stopped there.
    #[cfg(all(feature = "columnar", any(test, feature = "test-faults")))]
    pub fn set_table_replaced_hook(&self, hook: Option<Box<dyn FnMut() + Send>>) {
        *self.on_table_replaced.lock() = hook;
    }

    /// Run `hook` once a transaction creating a table has its tree and stamp,
    /// before it records them. For tests of a table dropped and created again
    /// in between.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn set_table_created_hook(&self, hook: Option<Box<dyn FnMut() + Send>>) {
        *self.on_table_created.lock() = hook;
    }

    /// Run `hook` once a checkpoint has pinned its trees and given the set
    /// of trees back, before it copies anything. For tests of what a
    /// checkpoint takes of an operation that starts after its pins.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn set_trees_pinned_hook(&self, hook: Option<Box<dyn FnMut() + Send>>) {
        *self.on_trees_pinned.lock() = hook;
    }

    /// Stop the journal, as a disk that does not answer would: every write
    /// and sync of it waits until the returned hold is dropped. `None` for a
    /// store kept in memory. For fault tests.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn hold_journal(&self) -> Option<JournalStall<'_>> {
        Some(JournalStall {
            _held: self.journal_in_use()?.lock().ok()?,
        })
    }

    /// The journal this store writes: its own, or the member-local one when
    /// its log is a consensus log. A store keeps one of the two once open.
    fn journal_in_use(&self) -> Option<&Arc<Mutex<EmbeddedOplog>>> {
        self.oplog
            .as_ref()
            .or_else(|| self.local_journal.as_ref().map(|local| local.log()))
    }

    /// Return `true` if a retained embedded oplog journal is active.
    pub fn has_journal(&self) -> bool {
        self.oplog.is_some()
    }

    /// The engine's current sequence number: every write already applied has a
    /// seqno at or below it, and every later write a higher one.
    ///
    /// Read it before starting work that must later fold in "everything since",
    /// then feed it to [`StorageEngine::changed_keys_since`]. Saves callers from
    /// importing the Layer-3 coordinator trait to reach the same value.
    pub fn current_seqno(&self) -> lsm_tree::SeqNo {
        self.coordinator.current_seqno()
    }

    /// Get approximate disk space used by the engine in bytes.
    pub fn disk_space(&self) -> StorageResult<u64> {
        Ok(self
            .coordinator
            .trees()
            .iter()
            .map(|(_, t)| t.disk_space())
            .sum())
    }

    /// Get the configured flush policy.
    pub fn flush_policy(&self) -> FlushPolicy {
        self.flush_policy
    }

    /// The oplog settings (segment rotation, retention, sync method) this
    /// engine was opened with: a log opened over the engine uses them.
    pub fn oplog_config(&self) -> &OplogJournalConfig {
        &self.oplog_config
    }

    /// Get the shared block cache.
    pub fn cache(&self) -> &Arc<lsm_tree::Cache> {
        self.coordinator.cache()
    }

    /// Whether this store holds any data of its own: one live key under any
    /// partition's [user-data prefix](Partition::user_data_prefix), in any
    /// namespace.
    ///
    /// Consensus state, partition routing and internal bookkeeping do not
    /// count, so a node that has only ever been started answers `false`
    /// however many times it was restarted. This is the question a node has
    /// to answer before it joins a group that already holds data: only the
    /// member a group is formed around brings data into it, and a joining
    /// node that brought its own would have to lose it silently.
    pub fn holds_user_data(&self) -> StorageResult<bool> {
        for &part in Partition::all().iter().filter(|part| part.is_deployment()) {
            let Some(prefix) = part.user_data_prefix() else {
                continue;
            };
            if self.system_prefix_scan(part, prefix)?.next().is_some() {
                return Ok(true);
            }
        }
        for namespace in self.coordinator.sets().namespace_ids() {
            if self.engine(namespace)?.holds_own_data()? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether this store has a history of its own a group it joined would
    /// have to lose: data of its own ([`Self::holds_user_data`]) or a
    /// namespace it created, even one that is empty or dropped since. Only
    /// the member a group is formed around brings either into it.
    ///
    /// # Errors
    ///
    /// The catalog or a tree cannot be read.
    pub fn holds_local_state(&self) -> StorageResult<bool> {
        // The catalog hands out ids from 1: an allocator past it means some
        // namespace was created here.
        Ok(crate::engine::metadata::namespace_allocator(self)? != 1 || self.holds_user_data()?)
    }
}

impl StorageEngine {
    /// Approximate live item count in a partition.
    ///
    /// Read straight off the LSM metadata, so it costs no scan — but it counts
    /// every version and tombstone the levels still hold, and knows nothing of
    /// labels or shards. It is an upper bound suitable for progress bars and
    /// ETAs, never for an answer a caller might present as a row count.
    pub fn approximate_len(&self, part: Partition) -> StorageResult<usize> {
        Ok(self.tree(part)?.approximate_len())
    }

    /// Whether the namespace holds one live key under any of its partitions'
    /// [user-data prefixes](Partition::user_data_prefix).
    fn holds_own_data(&self) -> StorageResult<bool> {
        for &part in Partition::all().iter().filter(|part| !part.is_deployment()) {
            let Some(prefix) = part.user_data_prefix() else {
                continue;
            };
            if self.prefix_scan(part, prefix)?.next().is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Force a major compaction on a specific partition.
    ///
    /// Flushes the memtable to SST first (compaction only sees SST data), then
    /// runs a major compaction that folds versions below the GC watermark.
    ///
    /// In production, compaction runs automatically in the background.
    /// This method is primarily for testing and manual maintenance.
    pub fn force_compaction(&self, part: Partition) -> StorageResult<()> {
        let tree = self.tree(part)?;
        // Flush memtable so compaction sees the latest data.
        self.write_out(self.tree_id(part), tree)?;
        // Compact/GC up to the CURRENT watermark only — never advance it here.
        // The watermark is the seqno below which no reader needs history; an
        // unpinned time-travel / AS OF read holds an older seqno the controller
        // cannot see, so forcing the watermark forward would collect state it
        // still observes. `seqno_threshold` is the fold/GC boundary: versions
        // below it may go, everything at or above it is preserved.
        //
        // A system partition has no such reader, so its threshold is brought
        // up to the live pins first: its own writes (this node's Raft state)
        // do not pass through the commit path that republishes it.
        if part.is_system() {
            self.coordinator.advance_gc_watermark();
        }
        let watermark = self.coordinator.gc_watermark_value_for(part);
        {
            let _maintenance = crate::engine::footprint::MaintenanceScope::enter();
            tree.major_compact(u64::MAX, watermark)?;
        }
        // The tree's levels changed: the monitor judges its write pressure
        // again, which it otherwise does only after a later flush.
        self.compaction_wake.notify();
        // Operand fold for commutative partitions is time-travel safe: it
        // rewrites each key's merged value with `put`, adding a new version on
        // top while leaving the older operands intact for reads at older
        // seqnos. It collapses the per-read operand cost without GC-ing history.
        if part.is_commutative() {
            self.collapse_merge_operands(part)?;
        }
        Ok(())
    }

    /// Fold accumulated merge operands in a commutative partition into one
    /// stored value per key in a single pass, returning the number of keys
    /// rewritten.
    ///
    /// Each `merge()` write appends an operand; a key touched `N` times carries
    /// `N` operands the merge operator re-applies on *every* read (`O(N)` per
    /// read). The background compactor folds these as the GC watermark advances,
    /// but convergence takes several passes; this reads each key once (folding
    /// the operands) and writes the folded value back with `put`, collapsing the
    /// chain to a single base value immediately. Use after a bulk load.
    pub fn collapse_merge_operands(&self, part: Partition) -> StorageResult<usize> {
        // Snapshot the merged state first; writing while the scan iterator is
        // live would re-read keys this pass has already rewritten.
        let mut folded: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        for guard in self.prefix_scan(part, b"")? {
            let (key, value) = guard.into_inner()?;
            folded.push((key.to_vec(), value.to_vec()));
        }
        let rewritten = folded.len();
        for (key, value) in folded {
            self.put(part, &key, &value)?;
        }
        Ok(rewritten)
    }

    /// Scan all key-value pairs in a partition whose keys start with the given prefix.
    ///
    /// Returns an iterator of [`StorageGuard`](crate::engine::StorageGuard)
    /// items. Use `guard.into_inner()` to get `(UserKey, UserValue)`.
    pub fn prefix_scan(&self, part: Partition, prefix: &[u8]) -> StorageResult<StorageIter> {
        self.scan_prefix_at(part, prefix, self.coordinator.current_seqno())
    }

    /// Prefix scan in descending key order (high to low) — the reverse-iteration
    /// counterpart of [`Self::prefix_scan`], walking the same double-ended LSM
    /// iterator from its high end. A "latest" / "last N within a prefix"
    /// consumer reads from the top and stops early instead of scanning the whole
    /// prefix and sorting.
    pub fn prefix_scan_rev(&self, part: Partition, prefix: &[u8]) -> StorageResult<StorageIter> {
        Ok(Box::new(
            self.scan_prefix_at(part, prefix, self.coordinator.current_seqno())?
                .rev(),
        ))
    }

    /// Whether anything of `part` may have been written at or after
    /// `since_seqno`, by the highest write the tree holds: read without
    /// looking at a key.
    ///
    /// # Errors
    ///
    /// The partition's tree is not open.
    pub fn may_have_changed_since(&self, part: Partition, since_seqno: u64) -> StorageResult<bool> {
        Ok(self
            .tree(part)?
            .get_highest_seqno()
            .is_some_and(|highest| highest >= since_seqno))
    }

    /// At or above every commit this handle's views can show that landed here:
    /// on a member the highest the group's log brought, else the latest
    /// timestamp a record of its trees has. A commit in flight that wrote
    /// nothing yet, and one refused, do not count.
    ///
    /// # Errors
    ///
    /// A partition's tree is not open.
    pub fn landed_commit_ceiling(&self) -> StorageResult<u64> {
        if let Some(applied) = self.applied_commit_ceiling() {
            return Ok(applied);
        }
        let mut latest = 0;
        for &part in Partition::all() {
            latest = latest.max(self.tree(part)?.get_highest_seqno().unwrap_or(0));
        }
        Ok(latest)
    }

    /// The members added to the adjacency lists of `range` at or after
    /// `since_seqno` (inclusive), as they were written: whether one is still
    /// a member is for the caller to read. Lists the store has folded
    /// together since name every member they hold, with the last commit in
    /// them. `paid` pays for what is returned.
    ///
    /// # Errors
    ///
    /// The scan failed, an operand is of no known shape, or the budget
    /// refused.
    pub(crate) fn adjacency_added_since(
        &self,
        range: (std::ops::Bound<Vec<u8>>, std::ops::Bound<Vec<u8>>),
        since_seqno: u64,
        mut paid: Option<&mut coordinode_core::budget::MemoryCharge<'_>>,
    ) -> StorageResult<Vec<AddedMembers>> {
        use lsm_tree::{AnyTree, ScanSinceEvent};

        let part = Partition::Adj;
        let mut added = Vec::new();
        let mut visited = paid
            .as_ref()
            .map(|paid| coordinode_core::budget::BatchedWork::new(paid.budget()));
        let mut collect = |ev: ScanSinceEvent| -> StorageResult<()> {
            if let Some(visited) = &mut visited {
                visited.add(1)?;
            }
            let (key, written, commit_ts) = match ev {
                ScanSinceEvent::Insert { key, value, seqno } => (key, value, seqno),
                ScanSinceEvent::MergeOperand {
                    key,
                    operand,
                    seqno,
                } => (key, operand, seqno),
                // A list taken away adds nobody.
                _ => return Ok(()),
            };
            if coverage::is_reserved(&key) {
                return Ok(());
            }
            if let Some(paid) = &mut paid {
                // The list of them grows to twice what it holds at most; a
                // member takes at least a byte as written.
                let entry = 2 * size_of::<AddedMembers>() + key.len();
                paid.grow((entry + written.len() * size_of::<u64>()) as u64)?;
            }
            let members: Vec<u64> = match written.first() {
                Some(
                    &(super::merge::TAG_ADD
                    | super::merge::TAG_REMOVE
                    | super::merge::TAG_ADD_BATCH),
                ) => super::change_feed::adj_operand(&written)
                    .map_err(|e| StorageError::Serialization(e.to_string()))?
                    .filter_map(|(is_added, member)| is_added.then_some(member))
                    .collect(),
                Some(_) => coordinode_core::graph::edge::PostingList::from_bytes(&written)
                    .map_err(|e| StorageError::Serialization(format!("adjacency posting: {e}")))?
                    .into_uids(),
                None => Vec::new(),
            };
            if let Some(paid) = &mut paid {
                // What was paid before the list was made, against what it takes.
                let (expected, taken) = (written.len(), members.capacity());
                if taken < expected {
                    paid.shrink(((expected - taken) * size_of::<u64>()) as u64);
                } else {
                    paid.grow(((taken - expected) * size_of::<u64>()) as u64)?;
                }
            }
            if members.is_empty() {
                return Ok(());
            }
            added.push(AddedMembers {
                key: key.to_vec(),
                members,
                commit_ts,
            });
            Ok(())
        };
        let failed =
            |e| StorageError::Io(format!("scan_since_seqno_in_range {}: {e}", part.name()));
        match self.tree(part)? {
            AnyTree::Standard(t) => {
                for ev in t
                    .scan_since_seqno_in_range(since_seqno, range)
                    .map_err(failed)?
                {
                    collect(ev)?;
                }
            }
            AnyTree::Blob(bt) => {
                for ev in bt
                    .scan_since_seqno_in_range(since_seqno, range)
                    .map_err(failed)?
                {
                    collect(ev)?;
                }
            }
        }
        if let Some(visited) = visited {
            visited.hand_over()?;
        }
        Ok(added)
    }

    /// Keys touched (written, merged, or deleted) at or after `since_seqno`
    /// (inclusive), deduplicated and sorted. Inclusive pairs with the snapshot
    /// convention (a snapshot at `S` sees versions strictly below `S`): the
    /// seqno a snapshot or cursor was taken at is exactly the first one it has
    /// not seen, so resuming from it misses nothing; a consumer that has
    /// processed a commit landed at `T` resumes from `T + 1`. O(delta): the
    /// lsm-tree surfaces only the keys whose version history reached
    /// `since_seqno`, instead of scanning the whole partition twice and
    /// diffing.
    ///
    /// Values are intentionally NOT returned — the caller re-reads the merged
    /// current value per key, so a key that accumulated merge operands (adj
    /// posting list, counter delta) is captured as its resolved state, not raw
    /// operands. Dispatches over `AnyTree`: KV-separated (blob) partitions use
    /// the blob scan path that resolves indirected values.
    ///
    /// A partition whose highest write is below `since_seqno` is answered
    /// from that bound alone: the scan holds its writers off and walks the
    /// whole active memtable before it filters. The bound rises once a write
    /// is wholly in, so one still landing during the call may be left out,
    /// as it is when it starts to land just after.
    pub fn changed_keys_since(
        &self,
        part: Partition,
        since_seqno: u64,
    ) -> StorageResult<Vec<Vec<u8>>> {
        let mut keys: Vec<Vec<u8>> = Vec::new();
        self.for_each_key_changed_since(part, since_seqno, |key| {
            keys.push(key.to_vec());
            Ok::<_, StorageError>(())
        })?;
        keys.sort_unstable();
        keys.dedup();
        Ok(keys)
    }

    /// [`Self::changed_keys_since`] for a statement: `paid` pays for each key
    /// before it is copied, and its budget ends the scan. A key goes to its
    /// place as it is met, once: nothing is left to order after the scan,
    /// where a cancellation would have to wait for it.
    pub(crate) fn changed_keys_since_within(
        &self,
        part: Partition,
        since_seqno: u64,
        mut paid: Option<&mut coordinode_core::budget::MemoryCharge<'_>>,
    ) -> StorageResult<std::collections::BTreeSet<Vec<u8>>> {
        use coordinode_core::budget::{BatchedWork, tree_bytes};

        let mut visited = paid.as_ref().map(|paid| BatchedWork::new(paid.budget()));
        let mut keys = std::collections::BTreeSet::new();
        self.for_each_key_changed_since(part, since_seqno, |key| {
            if let Some(visited) = &mut visited {
                visited.add(1)?;
            }
            if keys.contains(key) {
                return Ok(());
            }
            if let Some(paid) = &mut paid {
                let places = tree_bytes::<Vec<u8>, ()>(keys.len() + 1);
                let more = places - tree_bytes::<Vec<u8>, ()>(keys.len());
                paid.grow(more + key.len() as u64)?;
            }
            keys.insert(key.to_vec());
            Ok::<_, StorageError>(())
        })?;
        if let Some(visited) = visited {
            visited.hand_over()?;
        }
        Ok(keys)
    }

    /// [`Self::changed_keys_since`] for a reader that keeps less than the
    /// keys: `visit` sees each as it is met, once for every version of it
    /// that is as recent, in no order it may rely on.
    ///
    /// # Errors
    ///
    /// A storage failure, or the first error of `visit`.
    pub fn for_each_key_changed_since<E: From<StorageError>>(
        &self,
        part: Partition,
        since_seqno: u64,
        mut visit: impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        use lsm_tree::{AnyTree, ScanSinceEvent};

        if !self.may_have_changed_since(part, since_seqno)? {
            return Ok(());
        }
        #[cfg(any(test, feature = "test-faults"))]
        CHANGE_SCANS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        // The index tree's keys go back in the form callers address them.
        let bindings = match part {
            Partition::Idx => Some(self.installations()?.current()),
            _ => None,
        };
        let mut show = |ev: ScanSinceEvent| -> Result<(), E> {
            match ev {
                // A weak (single-delete) tombstone still means the key's
                // history advanced past `since_seqno`; for a changed-keys
                // consumer it is indistinguishable from a regular delete,
                // since the caller re-reads the merged current value per key.
                ScanSinceEvent::Insert { key, .. }
                | ScanSinceEvent::InsertCells { key, .. }
                | ScanSinceEvent::MergeOperand { key, .. }
                | ScanSinceEvent::PointTombstone { key, .. }
                | ScanSinceEvent::WeakTombstone { key, .. } => {
                    if coverage::is_reserved(&key) {
                        return Ok(());
                    }
                    if let Some(bindings) = &bindings
                        && let Some(generation) = bindings.logical(&key)?
                    {
                        let mut key = key.to_vec();
                        crate::engine::installation::put_generation(&mut key, generation);
                        return visit(&key);
                    }
                    visit(&key)
                }
                // The coverage fold's tombstone lies wholly in the reserved
                // namespace and touches no user key.
                ScanSinceEvent::RangeTombstone { end_key, .. }
                    if end_key.as_ref() <= coverage::USER_KEYSPACE_START =>
                {
                    Ok(())
                }
                // CoordiNode's Mutation set is Put / Delete / Merge only — it
                // never issues range deletes, so this is unreachable for our
                // data. Surface it loudly rather than silently miss keys.
                ScanSinceEvent::RangeTombstone { .. } => Err(StorageError::Io(
                    "range tombstone in scan_since_seqno: CoordiNode issues no range deletes"
                        .to_string(),
                )
                .into()),
            }
        };
        match self.tree(part)? {
            AnyTree::Standard(t) => {
                for ev in t.scan_since_seqno(since_seqno).map_err(|e| {
                    StorageError::Io(format!("scan_since_seqno {}: {e}", part.name()))
                })? {
                    show(ev)?;
                }
            }
            AnyTree::Blob(bt) => {
                for ev in bt.scan_since_seqno(since_seqno).map_err(|e| {
                    StorageError::Io(format!("scan_since_seqno {}: {e}", part.name()))
                })? {
                    show(ev)?;
                }
            }
        }
        Ok(())
    }

    /// Scan key-value pairs visible at a specific sequence number.
    ///
    /// Like [`Self::prefix_scan`], but reads at an arbitrary point-in-time.
    pub fn prefix_scan_at(
        &self,
        part: Partition,
        prefix: &[u8],
        seqno: lsm_tree::SeqNo,
    ) -> StorageResult<StorageIter> {
        self.check_snapshot_retained(part, seqno)?;
        self.scan_prefix_at(part, prefix, seqno)
    }

    /// Inclusive-bounded range scan: yields entries with keys `K` such
    /// that `start ≤ K ≤ end`. Convenience wrapper over
    /// [`MultiModalCoordinator::range_scan`](crate::engine::coordinator::MultiModalCoordinator::range_scan);
    /// used by callers that have
    /// decomposed a query into disjoint key intervals (e.g. spatial
    /// Z-curve subrange decomposition).
    pub fn range_scan(
        &self,
        part: Partition,
        start: &[u8],
        end: &[u8],
    ) -> StorageResult<StorageIter> {
        use std::ops::Bound;
        self.scan_range_at(
            part,
            Bound::Included(start),
            Bound::Included(end),
            self.coordinator.current_seqno(),
        )
    }

    /// Inclusive-bounded range scan in descending key order (high to low) — the
    /// reverse-iteration counterpart of [`Self::range_scan`]. A
    /// `descending … LIMIT n` consumer takes `n` from the high end and stops,
    /// avoiding a full forward scan + in-memory sort. Same `[start, end]`
    /// inclusive bounds.
    pub fn range_scan_rev(
        &self,
        part: Partition,
        start: &[u8],
        end: &[u8],
    ) -> StorageResult<StorageIter> {
        use std::ops::Bound;
        Ok(Box::new(
            self.scan_range_at(
                part,
                Bound::Included(start),
                Bound::Included(end),
                self.coordinator.current_seqno(),
            )?
            .rev(),
        ))
    }

    /// Seekable range scan over `[start, end]` at `seqno`. The returned iterator
    /// can `seek_to` an arbitrary key mid-walk, so one open iterator skips the
    /// dead bytes between disjoint subranges without reopening per-SST readers
    /// (spatial Z-curve skip-scan). `seqno` pins the read snapshot.
    pub fn range_seekable(
        &self,
        part: Partition,
        start: &[u8],
        end: &[u8],
        seqno: lsm_tree::SeqNo,
    ) -> StorageResult<SeekableStorageIter> {
        use std::ops::Bound;
        self.check_snapshot_retained(part, seqno)?;
        let tree = self.tree(part)?;
        let bindings = match part {
            Partition::Idx => Some(self.installations()?.current()),
            _ => None,
        };
        if let Some(bindings) = &bindings {
            bindings.check_history(
                Bound::Included(coverage::clamp_user_start(start)),
                Bound::Included(end),
                seqno,
            )?;
        }
        Ok(Box::new(crate::engine::installation::Seekable::open(
            part,
            tree,
            bindings.as_deref(),
            Bound::Included(coverage::clamp_user_start(start)),
            Bound::Included(end),
            seqno,
        )))
    }

    /// Create a new write batch for atomic, crash-safe mutations.
    pub fn write_batch(&self) -> WriteBatch<'_> {
        WriteBatch::new(self)
    }
}

impl Deployment {
    /// Get the tiered cache, if enabled.
    pub fn tiered_cache(&self) -> Option<&TieredCache> {
        self.tiered_cache.as_ref()
    }

    /// Get the access tracker.
    pub fn access_tracker(&self) -> &AccessTracker {
        &self.access_tracker
    }

    /// Take a snapshot of the current sequence number.
    ///
    /// A snapshot that is complete: everything below it has landed.
    ///
    /// The engine's own counter is not that. A commit takes its timestamp
    /// before it applies, so between the two there is a number the counter has
    /// already passed and whose effect is nowhere to be seen. A reader handed
    /// that number sees neither the write nor any sign that one is coming, and
    /// a writer built on such a read validates against a state that is missing
    /// the very commit it is racing: it finds nothing written, commits, and
    /// replaces an update that was never visible to it.
    ///
    /// So the snapshot stops below the oldest commit still in flight. Reads
    /// see sequence numbers strictly below it, so that commit is excluded
    /// rather than half-present, and a writer starting there is told about the
    /// conflict when it validates. The cost is that a snapshot taken during a
    /// commit lags by that commit, which is the definition of complete rather
    /// than a delay added on top of it.
    ///
    /// This is the deployment's complete snapshot, below every commit in
    /// flight: what a capture, a collection bound or a change-feed position
    /// needs. A read of one namespace takes
    /// [`StorageEngine::view_snapshot`].
    #[cfg_attr(feature = "stage-timing", track_caller)]
    pub fn snapshot(&self) -> lsm_tree::SeqNo {
        self.complete_snapshot_in(crate::engine::pending::ViewScope::Deployment)
    }

    /// [`Self::snapshot`] for a view of `scope`: below the commits in flight
    /// it can see.
    #[cfg_attr(feature = "stage-timing", track_caller)]
    pub(crate) fn complete_snapshot_in(
        &self,
        scope: crate::engine::pending::ViewScope,
    ) -> lsm_tree::SeqNo {
        #[cfg(feature = "stage-timing")]
        let (caller, start) = (std::panic::Location::caller(), std::time::Instant::now());
        let snapshot = self.pending_commits.complete_snapshot(
            scope,
            || self.coordinator.current_seqno(),
            std::time::Duration::from_millis(
                self.snapshot_wait
                    .load(std::sync::atomic::Ordering::Relaxed),
            ),
        );
        #[cfg(feature = "stage-timing")]
        crate::stage_timing::record_from("snapshot.call", caller, start);
        snapshot
    }

    /// The last commit timestamp whose every write, and every write below
    /// it, is applied here: a cut a derived structure that has folded what
    /// it took can claim. `None` while nothing is known to be complete.
    ///
    /// A standalone store learns of every commit before it lands, so its
    /// [`Self::snapshot`] is such a cut. A Raft member also applies commits
    /// stamped by a leader in log order, which need not be timestamp order:
    /// a commit stamped lower can still be on its way behind one stamped
    /// higher. Its cut is bounded by the closed bound of the entries applied
    /// here, below which every commit is already in the log before them.
    #[cfg_attr(feature = "stage-timing", track_caller)]
    pub fn complete_cut(&self) -> Option<u64> {
        self.complete_cut_below(self.snapshot())
    }

    /// [`Self::complete_cut`] as it stands now, below the commits in flight,
    /// without first waiting briefly for them to land. For a caller that
    /// waits for their withdrawal itself
    /// ([`PendingCommits::complete_at`](crate::engine::pending::PendingCommits::complete_at)),
    /// where that brief wait only delays it.
    pub fn complete_cut_now(&self) -> Option<u64> {
        self.complete_cut_now_in(crate::engine::pending::ViewScope::Deployment)
    }

    /// [`Self::complete_cut_now`] for a view of `scope`: below the commits in
    /// flight it can see and, on a member, under the view proven whole for
    /// it. The deployment's own is under the closed bound alone, which is what
    /// a change stream or an index build may advance to.
    pub fn complete_cut_now_in(&self, scope: crate::engine::pending::ViewScope) -> Option<u64> {
        use crate::engine::pending::ViewScope;
        let clock = || self.coordinator.current_seqno();
        match scope {
            ViewScope::Namespace(_) if self.raft_fence().is_some() => self
                .pending_commits
                .known_view_in(scope, self.closure_frontier(), clock)
                .checked_sub(1),
            _ => self.complete_cut_below(self.pending_commits.snapshot_floor_in(scope, clock)),
        }
    }

    /// The complete cut over a complete snapshot `snapshot`: a member's is
    /// bounded, besides, by the closed bound of the entries applied here.
    fn complete_cut_below(&self, snapshot: lsm_tree::SeqNo) -> Option<u64> {
        let bound = if self.raft_fence().is_some() {
            snapshot.min(self.closure_frontier())
        } else {
            snapshot
        };
        bound.checked_sub(1)
    }

    /// Wait, for at most `timeout`, until every commit at or below `through`
    /// is known complete here ([`Self::complete_cut`]); whether it is. Woken
    /// by the applies and by the closed bounds they raise, not polled.
    pub fn await_complete_through(&self, through: u64, timeout: std::time::Duration) -> bool {
        let reached = || self.complete_cut().is_some_and(|cut| cut >= through);
        if reached() {
            return true;
        }
        // Subscribed before the check that follows, so a bound raised between
        // the two still wakes the wait.
        let feed = self.applied_feed.subscribe(
            TreeId::system(Partition::Registry),
            16,
            false,
            crate::engine::applied::AppliedInterest::ChangesAndClosedBounds,
        );
        let deadline = std::time::Instant::now() + timeout;
        loop {
            if reached() {
                return true;
            }
            let Some(left) = deadline.checked_duration_since(std::time::Instant::now()) else {
                return false;
            };
            if left.is_zero() {
                return false;
            }
            let _ = feed.next(Some(left));
        }
    }

    /// How many breakpoint records the closure ledger keeps in the store;
    /// `None` while the store holds no ledger.
    pub fn closure_records_held(&self) -> Option<u64> {
        match self.closure_held.load(std::sync::atomic::Ordering::Acquire) {
            NO_CLOSURE_LEDGER => None,
            held => Some(held),
        }
    }

    /// The closed bound of the Raft entries applied here; see
    /// [`Self::complete_cut`].
    pub fn closure_frontier(&self) -> u64 {
        self.closure_frontier
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// The latest snapshot no entry still to apply here lands under, whoever
    /// leads now or later: the closed bound of the entries applied. `None`
    /// for a store no Raft log applies to, and for a member where nothing
    /// proves a view stable: one that has applied no entry carrying a bound,
    /// or reopened before the entries whose bound it had not flushed were
    /// applied again; one whose bound a tree does not serve, its content
    /// replaced since ([`Self::serve_replaced_trees`]); one a snapshot is
    /// being installed on.
    pub fn settled_view(&self) -> Option<lsm_tree::SeqNo> {
        match self.pending_commits.settled_view() {
            0 => None,
            settled => Some(settled),
        }
    }

    /// Whether a view of `scope` here can miss a commit at or below `bound`
    /// that an entry of the group's log still has to bring or to close; for
    /// 0, whether a member has no view to stand on at all. Never on a store
    /// no log applies to.
    pub fn is_unsettled_at(&self, bound: u64, scope: crate::engine::pending::ViewScope) -> bool {
        self.raft_fence().is_some() && !self.pending_commits.is_whole_above(bound, scope)
    }

    /// Record that an entry of `leading` is about to apply here, every entry
    /// of an earlier leadership that will ever commit having applied. The
    /// clock is brought past what they committed first: this member, once it
    /// leads after them, stamps nothing there.
    pub fn note_leadership(&self, leading: crate::engine::pending::Leadership) {
        if self.pending_commits.applied_leadership() == leading {
            return;
        }
        let committed = self
            .raft_effects_ceiling
            .load(std::sync::atomic::Ordering::Acquire);
        if let Some(oracle) = self.oracle() {
            oracle.advance_to(coordinode_core::txn::timestamp::Timestamp::from_raw(
                committed,
            ));
        }
        // A commit timestamp is microseconds since the epoch, far below the
        // type's end; none committed is the view at 0.
        let below = if committed == 0 { 0 } else { committed + 1 };
        self.pending_commits.note_leadership(leading, below);
    }

    /// Record that nothing the group's log still brings lands under the
    /// commits applied here but what this process appends itself and holds
    /// registered
    /// ([`PendingCommits::whole_view_in`](crate::engine::pending::PendingCommits::whole_view_in)).
    /// So it is once an entry this member appended while it led, whose writer
    /// this process answers, has applied in full, its closed bound included,
    /// before that writer is answered; and once a group's only voter, leading,
    /// has applied the whole log it opened with, before it appends a write.
    /// Called while no entry is applying.
    pub fn note_led_apply(&self) {
        // Entries apply one at a time: raised by this one and those before it.
        let applied = self
            .raft_effects_ceiling
            .load(std::sync::atomic::Ordering::Acquire);
        if applied > 0 {
            self.pending_commits.note_led_through(applied + 1);
        }
    }

    /// Whether a leader has to close a later bound for this member to have a
    /// settled view: its log has closed nothing, or less than its trees
    /// still serve.
    pub fn owes_first_bound(&self) -> bool {
        if self.settled_view().is_some() {
            return false;
        }
        let closed = self.closure_frontier();
        closed == 0 || self.oldest_readable_seqno() > closed
    }

    /// Publish the closed bound as the settled view if every tree serves it,
    /// else withdraw the one there was.
    pub(crate) fn settle_view(&self) {
        use std::sync::atomic::Ordering;
        let closed = self.closure_frontier();
        let serves = closed > 0
            && self.raft_fence().is_some()
            && !self.install_unfinished()
            && !self.ledger_owed.load(Ordering::Acquire)
            && self.trees_owed_at.load(Ordering::Acquire) == u64::MAX
            && self.oldest_readable_seqno() <= closed;
        self.pending_commits
            .note_settled(if serves { closed } else { 0 });
    }

    /// Hold the collection of history at the closed bound `below`, 0 for
    /// none: a member collects nothing before its first bound.
    fn hold_history_from(&self, below: u64) {
        let member = self.group_history || self.raft_fence().is_some();
        let floor = if below > 0 || (member && self.oracle().is_some()) {
            below
        } else {
            u64::MAX
        };
        self.coordinator.hold_closed_bound(floor);
    }

    /// The Schema writes entry `index` makes after its proposals, with the
    /// timestamp to write them at, when the entry changes the ledger: the
    /// ledger's head with the closed bound `below` it carries (`0` for
    /// none), a breakpoint record for each commit ceiling its proposals
    /// raised, and the removal of breakpoints no view the store serves still
    /// needs, a bounded batch of them. `None` when nothing changes. The plan
    /// is installed by [`Self::raise_closure_frontier`] once they landed.
    ///
    /// `replaying`: the entry's writes are already in the store, which a
    /// restart's replay skips; it retires nothing then, since its removals
    /// would be skipped too.
    ///
    /// The timestamp is the larger of the commit ceiling and the bound less
    /// one: no earlier than the entry's own writes, and below every commit
    /// the bound leaves open.
    ///
    /// # Errors
    ///
    /// The breakpoint records could not be read.
    pub fn closure_record(
        &self,
        below: u64,
        index: u64,
        replaying: bool,
    ) -> StorageResult<Option<(Vec<coordinode_core::txn::proposal::Mutation>, u64)>> {
        let retained = if replaying {
            0
        } else {
            self.oldest_readable_seqno()
        };
        let mut state = self.closure.lock();
        let pending = std::mem::take(&mut state.pending);
        let plan = state
            .ledger
            .plan(&pending, below, index, retained, &StoredBreakpoints(self))?;
        let writes = closure_writes(&state.ledger, &plan, below);
        state.prepared = Some(plan);
        Ok(writes)
    }

    /// The ledger the Schema tree holds now, for a rebuild that replays the
    /// closure records of the entries its source cut lacks
    /// ([`Self::replay_closure_record`]). Read with the applies paused, after
    /// the source's rows are installed.
    ///
    /// # Errors
    ///
    /// The head or the breakpoint records cannot be read, or the tree holds
    /// the ledger where an earlier layout kept it.
    pub fn closure_replay(&self) -> StorageResult<ClosureReplay> {
        Ok(ClosureReplay(self.stored_closure_ledger()?))
    }

    /// Write the closure records entry `index` makes, as the apply of the
    /// entry made them, into the Schema tree a rebuild is filling: `commits`
    /// are the `(index, commit_ts)` of its proposals, `below` the bound it
    /// carries (`0` for none), `sub` its closure record's position in the
    /// entry. Records the rebuild's source already holds (`held`) are not
    /// written again, and the replay retires nothing, as a restart's replay
    /// does. Call with the applies paused.
    ///
    /// # Errors
    ///
    /// The breakpoint records cannot be read or the records cannot be
    /// written.
    pub fn replay_closure_record(
        &self,
        replay: &mut ClosureReplay,
        commits: &[(u64, u64)],
        below: u64,
        index: u64,
        sub: u32,
        held: bool,
    ) -> StorageResult<()> {
        let plan = replay
            .0
            .plan(commits, below, index, 0, &StoredBreakpoints(self))?;
        if !held && let Some((records, at)) = closure_writes(&replay.0, &plan, below) {
            self.apply_raft_proposal(&records, at, index, sub, |tree| {
                tree.partition() != Some(Partition::Deployment)
            })?;
        }
        replay.0.install(&plan);
        Ok(())
    }

    /// Account for entry `index` once the writes [`Self::closure_record`]
    /// planned for it landed: install its breakpoints and retirements, and
    /// raise the closed bound to `below` (`0` for none). When it rose, tell
    /// every applied subscription that follows the closed bound, in every
    /// partition, even if the entry changed no keys there; a subscription to
    /// changes only is not told.
    ///
    /// # Errors
    ///
    /// No plan was made for the entry, or the breakpoint records it needs
    /// could not be read.
    pub fn raise_closure_frontier(&self, below: u64, index: u64) -> StorageResult<()> {
        let mut state = self.closure.lock();
        let plan = match state.prepared.take() {
            Some(plan) => {
                // The records just written applied as the entry's last
                // proposal: bookkeeping, not a commit of the log.
                state.pending.retain(|&(at, _)| at != index);
                plan
            }
            // An entry that adds no breakpoint needs no write; one that does
            // must have planned it, or a reader would be answered from a
            // breakpoint the store does not hold.
            None => {
                let pending = std::mem::take(&mut state.pending);
                let plan =
                    state
                        .ledger
                        .plan(&pending, below, index, 0, &StoredBreakpoints(self))?;
                if !plan.writes_no_breakpoint() {
                    return Err(StorageError::Io(format!(
                        "entry {index} raised a commit ceiling without its closure record"
                    )));
                }
                plan
            }
        };
        let raised = state.ledger.install(&plan);
        self.closure_held
            .store(state.ledger.held(), std::sync::atomic::Ordering::Release);
        if !raised {
            return Ok(());
        }
        let below = state.ledger.below();
        drop(state);
        // Entries apply one at a time: nothing else raises it meanwhile.
        if below > self.closure_frontier() {
            self.closure_frontier
                .store(below, std::sync::atomic::Ordering::Release);
            if self.settled_view().is_some() {
                // Shown before collection may follow it: a reader that finds
                // the watermark moved up to the bound finds the view there
                // too, never the one before, whose pin would be refused.
                self.pending_commits.note_settled(below);
                self.coordinator.hold_closed_bound(below);
            } else {
                // The first one is shown only once every tree is known to
                // serve it, the watermark included.
                self.coordinator.hold_closed_bound(below);
                self.settle_view();
            }
            self.applied_feed.closed(index, below - 1);
        }
        Ok(())
    }

    /// The latest commit a read at snapshot `view` can have seen that a
    /// member applying the same log can also be brought to see: on a Raft
    /// store, the larger of the view's complete cut and the highest commit
    /// applied here, which the leader's closed bound covers once it is
    /// handed out; `None` for a store without Raft, whose own clock bounds
    /// every commit it holds.
    ///
    /// A read's causal receipt stops here rather than at its snapshot
    /// timestamp: a snapshot taken from the clock can be later than any
    /// commit, and an idle group never closes a bound up to it, so a later
    /// read bounded by it would never be ready.
    ///
    /// The cut is the view's own: below every commit at or below `view`
    /// still in flight and below the closed bound, read as it stands. A
    /// commit stamped after the view is no part of what the read saw, and
    /// the receipt neither waits for it nor for one below the view. A Raft
    /// entry whose write the read may have seen is covered by the effects
    /// ceiling, raised before that write lands; a commit only admitted here,
    /// not yet in the log, never is.
    pub fn observed_commit_ceiling(&self, view: u64) -> Option<u64> {
        self.raft_fence()?;
        let applied = self
            .raft_effects_ceiling
            .load(std::sync::atomic::Ordering::Acquire);
        let complete = self
            .pending_commits
            .snapshot_floor(|| view)
            .min(self.closure_frontier());
        Some(
            complete
                .checked_sub(1)
                .map_or(applied, |cut| cut.max(applied)),
        )
    }

    /// The causal receipt of a read at the exclusive snapshot `view`: the
    /// view's last timestamp, cut to [`Self::observed_commit_ceiling`] on a
    /// Raft store. It covers everything the read saw and names no later
    /// state, and a member applying the same log can be brought to it, so it
    /// bounds a later read of the session without waiting on a point no
    /// commit closes. One rule for a statement's receipt and for the commit
    /// of a transaction that wrote nothing. `None` for a view at 0, which saw
    /// nothing.
    pub fn view_receipt(&self, view: u64) -> Option<u64> {
        let through = view.checked_sub(1)?;
        Some(
            self.observed_commit_ceiling(view)
                .map_or(through, |ceiling| through.min(ceiling)),
        )
    }

    /// A scheduling hint for the closer: a committed Raft entry reaching
    /// this node may carry a commit the closed bound does not cover yet. A
    /// leader that took over from one lost before it covered its last
    /// commits closes them: nothing else would, while no new write comes.
    /// It is raised before the entry finishes applying, so it never proves
    /// the entry ready; the closer checks its own state.
    pub fn effects_past_closure(&self) -> bool {
        self.raft_effects_ceiling
            .load(std::sync::atomic::Ordering::Acquire)
            >= self.closure_frontier()
    }

    /// The highest commit of the group's log landed here, or landing now;
    /// `None` for a store no log applies to.
    pub fn applied_commit_ceiling(&self) -> Option<u64> {
        self.raft_fence()?;
        Some(
            self.raft_effects_ceiling
                .load(std::sync::atomic::Ordering::Acquire),
        )
    }

    /// Raise the effects ceiling to `commit_ts`, a committed Raft entry's,
    /// before its first write lands here.
    pub(crate) fn note_raft_effects(&self, commit_ts: u64) {
        self.raft_effects_ceiling
            .fetch_max(commit_ts, std::sync::atomic::Ordering::AcqRel);
    }

    /// Record that the Raft entry at `index` carrying `commit_ts` applied
    /// here. Entries apply in log order, so the prefix's ceiling only grows;
    /// the entry's closure record makes it a breakpoint readers see.
    pub(crate) fn note_raft_applied(&self, index: u64, commit_ts: u64) {
        self.closure.lock().pending.push((index, commit_ts));
    }

    /// The commit timestamp a read must reach to hold every commit of the
    /// Raft log through `index`, an index this member has applied: the
    /// highest commit of that prefix exactly, never one of a later prefix, so
    /// a read at an old position waits on no later writer. Once no read the
    /// store still serves can tell apart a run of old prefixes, it answers
    /// with the last of their ceilings, which every such read reaches.
    ///
    /// # Errors
    ///
    /// The breakpoint records could not be read.
    pub fn commit_ceiling_through(&self, index: u64) -> StorageResult<u64> {
        match self.commit_ceiling_at(index)? {
            CommitCeiling::Known(ceiling) => Ok(ceiling),
            CommitCeiling::Stored(stored) => self.read_stored_ceiling(stored),
        }
    }

    /// [`Self::commit_ceiling_through`] as far as memory answers it, without
    /// a read of the store: a position older than the breakpoints kept in
    /// memory is answered by [`Self::read_stored_ceiling`], a read of a
    /// stored record that holds up nothing else here while it runs.
    ///
    /// # Errors
    ///
    /// The Schema tree is owed a rebuild: the ledger it is to install is not
    /// in place, and none other answers for it.
    pub fn commit_ceiling_at(&self, index: u64) -> StorageResult<CommitCeiling> {
        let state = self.closure.lock();
        if self.ledger_owed.load(std::sync::atomic::Ordering::Acquire) {
            return Err(StorageError::InvalidConfig(
                "the Schema partition is owed a rebuild; its closure ledger is not in place".into(),
            ));
        }
        Ok(match state.ledger.ceiling_at(index) {
            crate::engine::closure_ledger::Ceiling::Known(ceiling) => CommitCeiling::Known(ceiling),
            crate::engine::closure_ledger::Ceiling::Stored(stored) => {
                CommitCeiling::Stored(stored.installed_in(state.installation))
            }
        })
    }

    /// Read a commit ceiling [`Self::commit_ceiling_at`] left to the stored
    /// records. Blocks on the read; it holds no lock the applies or other
    /// lookups take.
    ///
    /// # Errors
    ///
    /// The breakpoint records could not be read, or
    /// [`StorageError::ClosureLedgerReplaced`]: a Schema rebuild replaced the
    /// ledger `stored` was selected from while it was read.
    pub fn read_stored_ceiling(&self, stored: StoredCeiling) -> StorageResult<u64> {
        let found = stored.find(&StoredBreakpoints(self))?;
        // Checked once the read is done: a rebuild raises the installation
        // before it clears the tree, under this lock, so a read that met any
        // of its writes sees the installation moved.
        let state = self.closure.lock();
        if state.installation != stored.installation() {
            return Err(StorageError::ClosureLedgerReplaced);
        }
        Ok(found.unwrap_or_else(|| {
            // Found empty: perhaps retired under the read, which the ledger
            // answers from memory.
            state
                .ledger
                .ceiling_unstored(stored, state.prepared.as_ref())
        }))
    }

    /// Read the closed bound and the commit ceilings of the log applied here
    /// from their stored record: when the store opens and when a snapshot
    /// replaced it. A store whose applied entries carried no commit and no
    /// bound has none.
    ///
    /// A deployment tree owed a rebuild answers none: it holds the records
    /// it had before a transfer or the copy a transfer cut short brought,
    /// and neither is the ledger the finished rebuild installs.
    ///
    /// # Errors
    ///
    /// The record cannot be read or is malformed.
    pub fn reload_closure_frontier(&self) -> StorageResult<()> {
        if self.ledger_owed.load(std::sync::atomic::Ordering::Acquire) {
            self.answer_closure_ledger(crate::engine::closure_ledger::ClosureLedger::default());
            return Ok(());
        }
        self.install_stored_closure_ledger()
    }

    /// Answer from the ledger the deployment tree holds, whatever is owed:
    /// what a rebuild does as it finishes, before its intent goes.
    fn install_stored_closure_ledger(&self) -> StorageResult<()> {
        let ledger = self.stored_closure_ledger()?;
        self.answer_closure_ledger(ledger);
        Ok(())
    }

    /// Make `ledger` the one the closed bound and the commit ceilings are
    /// answered from.
    fn answer_closure_ledger(&self, ledger: crate::engine::closure_ledger::ClosureLedger) {
        // The bound can be another history's, below the one shown so far.
        self.pending_commits.note_settled(0);
        self.closure_frontier
            .store(ledger.below(), std::sync::atomic::Ordering::Release);
        self.hold_history_from(ledger.below());
        self.raft_effects_ceiling.store(
            ledger.applied_ceiling(),
            std::sync::atomic::Ordering::Release,
        );
        self.closure_held
            .store(ledger.held(), std::sync::atomic::Ordering::Release);
        let mut state = self.closure.lock();
        let installation = state.installation + 1;
        *state = ClosureState {
            ledger,
            installation,
            ..ClosureState::default()
        };
        drop(state);
        self.settle_view();
    }

    /// The ledger the deployment tree holds: its head with the newest
    /// breakpoints, read from the top (never the whole window), and the
    /// first one after its anchor; empty when the tree holds no head.
    fn stored_closure_ledger(&self) -> StorageResult<crate::engine::closure_ledger::ClosureLedger> {
        use crate::engine::closure_ledger::{
            BREAKPOINT_PREFIX, Breakpoint, ClosureLedger, HEAD_KEY,
        };
        use lsm_tree::{AbstractTree, Guard as _};
        let tree = self.system_tree(Partition::Deployment)?;
        let Some(bytes) = tree.get(HEAD_KEY, lsm_tree::SeqNo::MAX)? else {
            return Ok(ClosureLedger::default());
        };
        ClosureLedger::decode(
            &bytes,
            tree.prefix(BREAKPOINT_PREFIX, lsm_tree::SeqNo::MAX, None)
                .rev()
                .map(|guard| {
                    let (key, value) = guard.into_inner()?;
                    Breakpoint::decode(&key, &value)
                }),
            &StoredBreakpoints(self),
        )
    }

    /// Hand `visit` the ledger's records as the deployment tree holds them at
    /// `seqno`: what a copy of the partition carries beside its rows, from
    /// the same cut. Only these of the reserved records: coverage and
    /// installation records keep their own rules. In key order: the
    /// breakpoints sort before the head, and both before every user key.
    pub(crate) fn visit_closure_rows_at(
        &self,
        seqno: lsm_tree::SeqNo,
        mut visit: impl FnMut(lsm_tree::UserKey, lsm_tree::UserValue) -> StorageResult<()>,
    ) -> StorageResult<()> {
        use crate::engine::closure_ledger::{BREAKPOINT_PREFIX, HEAD_KEY};
        use lsm_tree::{AbstractTree, Guard as _};
        let tree = self.system_tree(Partition::Deployment)?;
        for guard in tree.prefix(BREAKPOINT_PREFIX, seqno, None) {
            let (key, value) = guard.into_inner()?;
            visit(key, value)?;
        }
        if let Some(head) = tree.get(HEAD_KEY, seqno)? {
            visit(HEAD_KEY.into(), head)?;
        }
        Ok(())
    }
}

impl StorageEngine {
    /// Open a tap on this namespace's `partition` and return it with a
    /// snapshot: every write to the namespace's tree is either visible at the
    /// snapshot or delivered by the tap, whatever timestamp it lands at.
    /// Another namespace's writes to the same partition reach no tap of this
    /// one.
    ///
    /// A write finishing before the tap opens is at or below the returned
    /// seqno. On a Raft store an apply lands at the leader's timestamp,
    /// which can be above this node's clock until the apply advances it, so
    /// the snapshot is read while no entry applies.
    ///
    /// Pin the snapshot (with [`Deployment::pin_snapshot_at`]) before reading at
    /// it. Blocks on a Raft store; call it off the async runtime.
    ///
    /// # Errors
    ///
    /// The errors of pausing the Raft applies.
    pub fn tap_writes(
        &self,
        partition: Partition,
    ) -> StorageResult<(crate::engine::tap::WriteTap, lsm_tree::SeqNo)> {
        let tap = self.write_taps.open(self.tree_id(partition));
        let at = self.tap_snapshot()?;
        Ok((tap, at))
    }

    /// Follow the commits applied to this namespace's `partition` (the
    /// system set's for a deployment partition) from now on, queueing at
    /// most `capacity` events; see [`crate::engine::applied`]. Another
    /// namespace's commits to the same partition are not reported.
    ///
    /// Reported, after they are in the store: the entries the Raft state
    /// machine applies through [`Deployment::apply_raft_proposal`] (with
    /// their log index), and the local commits of an engine without Raft
    /// through [`Deployment::commit_journaled`] (with their journal index) or
    /// [`Deployment::apply_proposal_at`] (with index 0). Every rise of the
    /// closed bound is reported too, as an event with no keys.
    pub fn subscribe_applied(
        &self,
        partition: Partition,
        capacity: usize,
    ) -> crate::engine::applied::AppliedSubscription {
        self.applied_feed.subscribe(
            self.tree_id(partition),
            capacity,
            false,
            crate::engine::applied::AppliedInterest::ChangesAndClosedBounds,
        )
    }

    /// [`Self::subscribe_applied`] handed only the entries that changed the
    /// partition's keys and its replacements: a rise of the closed bound that
    /// changed none of them does not wake the consumer.
    pub fn subscribe_applied_changes(
        &self,
        partition: Partition,
        capacity: usize,
    ) -> crate::engine::applied::AppliedSubscription {
        self.applied_feed.subscribe(
            self.tree_id(partition),
            capacity,
            false,
            crate::engine::applied::AppliedInterest::Changes,
        )
    }

    /// [`Self::subscribe_applied`] whose events stay after they are handed
    /// out until the consumer releases them
    /// ([`crate::engine::applied::AppliedPosition::release`]), counting
    /// toward `capacity` meanwhile: readers of the consumer's state learn
    /// which keys it has not folded yet from
    /// [`crate::engine::applied::AppliedPosition::pending`].
    pub fn subscribe_applied_retained(
        &self,
        partition: Partition,
        capacity: usize,
    ) -> crate::engine::applied::AppliedSubscription {
        self.applied_feed.subscribe(
            self.tree_id(partition),
            capacity,
            true,
            crate::engine::applied::AppliedInterest::ChangesAndClosedBounds,
        )
    }
}

impl Deployment {
    /// How many applied commits a derived-index worker's retained
    /// subscription holds ([`StorageConfig::index_feed_capacity`]).
    pub fn index_feed_capacity(&self) -> usize {
        self.index_feed_capacity
    }

    /// Applied commits the text index worker folds in one step, and rows one
    /// step of its passes writes ([`StorageConfig::text_index_batch`]).
    pub fn text_index_batch(&self) -> usize {
        self.text_index_batch
    }

    /// How often the text index worker retries what it could not finish
    /// ([`StorageConfig::text_index_retry_ms`]).
    pub fn text_index_retry(&self) -> std::time::Duration {
        self.text_index_retry
    }

    /// Whether reads keep copies of temporal node states
    /// ([`StorageConfig::temporal_node_copies`]).
    pub fn temporal_node_copies(&self) -> bool {
        self.temporal_node_copies
    }

    /// Run `hook` between each entry's store write and its publication to
    /// the subscribers, so a test can look at what a reader sees then.
    #[cfg(any(test, feature = "test-faults"))]
    pub fn pause_applies_after_write(&self, hook: Arc<dyn Fn() + Send + Sync>) {
        *self.applied_feed.between_write_and_publish.lock() = Some(hook);
    }

    /// Start `tap` over after it reported
    /// [`Tapped::Replaced`](crate::engine::tap::Tapped::Replaced): discard
    /// what it holds and return a fresh snapshot with the guarantee of
    /// [`StorageEngine::tap_writes`].
    ///
    /// # Errors
    ///
    /// The errors of pausing the Raft applies.
    pub fn rebase_tap(&self, tap: &crate::engine::tap::WriteTap) -> StorageResult<lsm_tree::SeqNo> {
        tap.reset();
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        self.tap_snapshot()
    }

    fn tap_snapshot(&self) -> StorageResult<lsm_tree::SeqNo> {
        let Some(fence) = self.raft_fence() else {
            return Ok(self.coordinator.current_seqno());
        };
        let mut at = 0;
        fence.with_applies_paused(&mut |_, _| {
            at = self.coordinator.current_seqno();
            Ok(())
        })?;
        Ok(at)
    }

    /// Allocate a seqno and return it: every snapshot taken before this
    /// call is at or below it, every one taken after is above it. Pair with
    /// [`StorageEngine::await_transactions_through`] to wait for the transactions
    /// already running when something changed.
    pub fn snapshot_boundary(&self) -> lsm_tree::SeqNo {
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let boundary = self.next_seqno();
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        boundary
    }

    /// The taps open on this engine, for the write paths outside this file.
    pub(crate) fn write_taps(&self) -> &crate::engine::tap::WriteTaps {
        &self.write_taps
    }

    /// How many subscriptions to the applies are open.
    #[cfg(test)]
    pub(crate) fn applied_subscriptions(&self) -> usize {
        self.applied_feed.open()
    }

    /// How long a snapshot waits for the commits still landing.
    pub fn snapshot_wait_ms(&self) -> u64 {
        self.snapshot_wait
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Change that wait without a restart.
    ///
    /// Zero makes a snapshot step behind an unapplied commit immediately
    /// rather than waiting for it: still complete, but older, and a writer
    /// starting from it can conflict with its own last commit.
    pub fn set_snapshot_wait_ms(&self, ms: u64) {
        self.snapshot_wait
            .store(ms, std::sync::atomic::Ordering::Relaxed);
    }

    /// Creates a point-in-time snapshot at a specific sequence number.
    ///
    /// Returns `Some(seqno)` always — lsm-tree handles future seqnos by
    /// returning the latest visible version of each key. Reads through a
    /// snapshot below [`Self::gc_watermark`] fail with
    /// [`StorageError::SnapshotOutsideRetention`]; pin the seqno first
    /// ([`Self::pin_snapshot_at`]) to hold the watermark for a longer read.
    pub fn snapshot_at(&self, seqno: lsm_tree::SeqNo) -> Option<lsm_tree::SeqNo> {
        Some(seqno)
    }
}

impl StorageEngine {
    /// Inspect a value borrowed from its LSM owner at the selected snapshot.
    /// The owner remains alive until `inspect` returns; its borrow cannot
    /// escape in `R`. No payload is copied into an intermediate byte buffer.
    /// Retention and visibility checks are the same as [`Self::snapshot_get`].
    pub fn with_snapshot_value<R>(
        &self,
        snapshot: &lsm_tree::SeqNo,
        part: Partition,
        key: &[u8],
        inspect: impl FnOnce(Option<&[u8]>) -> R,
    ) -> StorageResult<R> {
        self.with_snapshot_record(snapshot, part, key, |record| {
            inspect(record.map(|(payload, _)| payload))
        })
    }

    /// [`Self::with_snapshot_value`] handing `inspect` the value's revision
    /// beside it, from the bytes this one read found: the timestamp of the
    /// commit that wrote it, or [`crate::engine::revision::UNKNOWN`] for a
    /// record that names none.
    ///
    /// # Errors
    ///
    /// As [`Self::with_snapshot_value`].
    #[inline]
    pub fn with_snapshot_record<R>(
        &self,
        snapshot: &lsm_tree::SeqNo,
        part: Partition,
        key: &[u8],
        inspect: impl FnOnce(Option<(&[u8], u64)>) -> R,
    ) -> StorageResult<R> {
        self.check_snapshot_retained(part, *snapshot)?;
        self.check_history_of(part, key, *snapshot)?;
        let mut buf = Vec::new();
        let Some(stored) = self.stored_key(part, key, &mut buf) else {
            return Ok(inspect(None));
        };
        let value = self.tree(part)?.get(stored, *snapshot)?;
        let record = match &value {
            Some(stored) => Some(crate::engine::revision::record_of(part, key, stored)?),
            None => None,
        };
        Ok(inspect(record))
    }

    /// Refuse a read of the index generation `key` belongs to at a snapshot
    /// below the history its copy here holds.
    fn check_history_of(
        &self,
        part: Partition,
        key: &[u8],
        seqno: lsm_tree::SeqNo,
    ) -> StorageResult<()> {
        if part == Partition::Idx {
            self.installations()?
                .current()
                .check_key_history(key, seqno)?;
        }
        Ok(())
    }

    /// Read a value through a previously taken snapshot.
    ///
    /// Returns the value as it was at the snapshot seqno — writes after
    /// the snapshot are invisible.
    pub fn snapshot_get(
        &self,
        snapshot: &lsm_tree::SeqNo,
        part: Partition,
        key: &[u8],
    ) -> StorageResult<Option<bytes::Bytes>> {
        self.check_snapshot_retained(part, *snapshot)?;
        self.snapshot_get_unchecked(snapshot, part, key)
    }

    /// [`Self::snapshot_get`] without the retention check, for a visibility
    /// probe whose caller pinned or bounded the snapshot itself.
    pub(crate) fn snapshot_get_unchecked(
        &self,
        snapshot: &lsm_tree::SeqNo,
        part: Partition,
        key: &[u8],
    ) -> StorageResult<Option<bytes::Bytes>> {
        let tree = self.tree(part)?;
        self.check_history_of(part, key, *snapshot)?;
        let mut buf = Vec::new();
        let Some(stored) = self.stored_key(part, key, &mut buf) else {
            return Ok(None);
        };
        let value = tree.get(stored, *snapshot)?;
        Ok(crate::engine::revision::user_bytes(part, key, value)?)
    }

    /// Batch point lookup through a previously taken snapshot — the
    /// snapshot-pinned counterpart of [`Self::multi_get`]. Returns a value (or
    /// `None`) per input key in order, fetched with one
    /// [`lsm_tree::AbstractTree::multi_get`] at `snapshot`. Bypasses the tiered
    /// cache (the cache tracks the live seqno, not historical snapshots), so
    /// MVCC reads stay snapshot-consistent.
    pub fn snapshot_multi_get(
        &self,
        snapshot: &lsm_tree::SeqNo,
        part: Partition,
        keys: &[&[u8]],
    ) -> StorageResult<Vec<Option<bytes::Bytes>>> {
        let mut out: Vec<Option<bytes::Bytes>> = vec![None; keys.len()];
        self.snapshot_multi_get_each(snapshot, part, keys, None, |slot, value| {
            out[slot] = value.map(StoredValue::to_bytes);
            Ok::<(), StorageError>(())
        })?;
        Ok(out)
    }

    /// [`Self::snapshot_multi_get`] handing each key's value to `each` as a
    /// view into the tree's block, as [`Self::multi_get_each`] does.
    ///
    /// # Errors
    ///
    /// A storage failure (a snapshot no longer retained among them), the
    /// budget's refusal, or what `each` returns.
    pub fn snapshot_multi_get_each<
        E: From<StorageError> + From<coordinode_core::budget::BudgetStop>,
    >(
        &self,
        snapshot: &lsm_tree::SeqNo,
        part: Partition,
        keys: &[&[u8]],
        budget: Option<&coordinode_core::budget::QueryBudget>,
        mut each: impl FnMut(usize, Option<StoredValue<'_>>) -> Result<(), E>,
    ) -> Result<(), E> {
        self.check_snapshot_retained(part, *snapshot)?;
        for key in keys {
            self.check_history_of(part, key, *snapshot)?;
        }
        // Before the values, to go after them.
        let mut lists = TreeReadLists::reserve(budget, keys.len())?;
        let values = self.stored_multi_get_stamped(part, keys, *snapshot)?;
        lists.read();
        for (slot, (key, value)) in keys.iter().zip(&values).enumerate() {
            let Some(stored) = value else {
                each(slot, None)?;
                continue;
            };
            // A view of the payload inside the tree's buffer: no copy.
            let (payload, revision) = crate::engine::revision::record_of(part, key, stored)
                .map_err(StorageError::from)?;
            each(slot, Some(StoredValue::Tree(payload, revision)))?;
        }
        Ok(())
    }

    /// Scan keys by prefix through a previously taken snapshot.
    ///
    /// Returns a vector of (key, value) pairs visible at the snapshot seqno.
    pub fn snapshot_prefix_scan(
        &self,
        snapshot: &lsm_tree::SeqNo,
        part: Partition,
        prefix: &[u8],
    ) -> StorageResult<Vec<(Vec<u8>, bytes::Bytes)>> {
        let mut results = Vec::new();
        for guard in self.snapshot_prefix_iter(snapshot, part, prefix)? {
            let (key, value) = guard.into_owned()?;
            results.push((key, bytes::Bytes::copy_from_slice(&value)));
        }
        Ok(results)
    }

    /// [`Self::snapshot_prefix_scan`] with each value as stored, its revision
    /// stamp included: the rows a copy of the partition carries, so the copy
    /// keeps every record's revision.
    pub(crate) fn snapshot_prefix_scan_stored(
        &self,
        snapshot: &lsm_tree::SeqNo,
        part: Partition,
        prefix: &[u8],
    ) -> StorageResult<Vec<(Vec<u8>, Vec<u8>)>> {
        let mut results = Vec::new();
        for guard in self.snapshot_prefix_iter(snapshot, part, prefix)? {
            let (key, value) = guard.into_stored()?;
            results.push((key.to_vec(), value.to_vec()));
        }
        Ok(results)
    }

    /// Lazy counterpart of [`Self::snapshot_prefix_scan`]: entries are read as
    /// the caller pulls them, so a caller that stops early reads only what it
    /// consumed instead of the whole prefix.
    pub fn snapshot_prefix_iter(
        &self,
        snapshot: &lsm_tree::SeqNo,
        part: Partition,
        prefix: &[u8],
    ) -> StorageResult<StorageIter> {
        self.check_snapshot_retained(part, *snapshot)?;
        self.scan_prefix_at(part, prefix, *snapshot)
    }

    /// The entries of `part` in `[start, end)` at `snapshot`, read as the
    /// caller pulls them: a paged walk resumes where it stopped rather than
    /// reading past what it already took.
    pub fn snapshot_range_iter(
        &self,
        snapshot: &lsm_tree::SeqNo,
        part: Partition,
        start: &[u8],
        end: &[u8],
    ) -> StorageResult<StorageIter> {
        use std::ops::Bound;
        self.check_snapshot_retained(part, *snapshot)?;
        self.scan_range_at(
            part,
            Bound::Included(start),
            Bound::Excluded(end),
            *snapshot,
        )
    }

    /// The version of a record: the timestamp of the commit that last wrote
    /// it, or `None` when no live row is there.
    ///
    /// This is the value a caller compares against when it writes on the
    /// condition that nobody else has. It is the commit timestamp rather than
    /// a counter of its own, because the commit that wrote the row is exactly
    /// what a conditional write is asking about, and inventing a second
    /// number would mean keeping two things in step for no gain.
    ///
    /// The revision is the stamp the record's value carries, so it survives
    /// every rewrite of the
    /// record by storage: compaction, a copy of the partition installed
    /// elsewhere, a reopen.
    ///
    /// A commutative partition has no version to give: adjacency and counter
    /// rows are folded from operands rather than replaced, so there is no
    /// single commit that last wrote one. Asking is a caller error rather
    /// than an answer of `None`, which would read as "nothing is there".
    ///
    /// # Errors
    ///
    /// [`StorageError::RevisionUnavailable`] for a live record whose original
    /// commit timestamp is not known; [`StorageError::InvalidConfig`] for a
    /// commutative partition; a read failure.
    pub fn record_version(
        &self,
        part: Partition,
        key: &[u8],
    ) -> StorageResult<Option<lsm_tree::SeqNo>> {
        let Some(value) = self.get_versioned_at_rest(part, key)? else {
            return Ok(None);
        };
        Ok(Some(Self::revision_of(part, &value)?.1))
    }

    /// The version of a record as a read at `snapshot` saw it: the revision
    /// of the value visible there, so a value read at `snapshot` and this
    /// version are of one write. `None` when no live row is visible there.
    ///
    /// # Errors
    ///
    /// As [`Self::record_version`]; the snapshot is no longer retained.
    pub fn record_version_at(
        &self,
        snapshot: &lsm_tree::SeqNo,
        part: Partition,
        key: &[u8],
    ) -> StorageResult<Option<lsm_tree::SeqNo>> {
        let Some(value) = self.versioned_at(snapshot, part, key)? else {
            return Ok(None);
        };
        Ok(Some(Self::revision_of(part, &value)?.1))
    }

    /// [`Self::get_conditioned`] as a read at `snapshot` sees the record:
    /// the value visible there with the condition a write on that value
    /// names, both of one write. For the engine's own catalog readers that
    /// bind work done at `snapshot` to the record as it saw it: a later write
    /// moves the condition and refuses that work. `None` when no live row is
    /// visible there.
    ///
    /// # Errors
    ///
    /// As [`Self::record_condition`]; the snapshot is no longer retained.
    pub fn get_conditioned_at(
        &self,
        snapshot: &lsm_tree::SeqNo,
        part: Partition,
        key: &[u8],
    ) -> StorageResult<Option<(bytes::Bytes, lsm_tree::SeqNo)>> {
        let Some(value) = self.versioned_at(snapshot, part, key)? else {
            return Ok(None);
        };
        let (payload, condition) = Self::condition_of(&value)?;
        Ok(Some((bytes::Bytes::copy_from_slice(payload), condition)))
    }

    /// The stored value of a versioned record visible at `snapshot`, its
    /// revision stamp included, after the checks every versioned read at a
    /// snapshot makes.
    fn versioned_at(
        &self,
        snapshot: &lsm_tree::SeqNo,
        part: Partition,
        key: &[u8],
    ) -> StorageResult<Option<lsm_tree::UserValue>> {
        Self::check_versioned(part, key)?;
        self.check_snapshot_retained(part, *snapshot)?;
        self.check_history_of(part, key, *snapshot)?;
        let mut buf = Vec::new();
        let Some(stored) = self.stored_key(part, key, &mut buf) else {
            return Ok(None);
        };
        Ok(self.tree(part)?.get(stored, *snapshot)?)
    }

    /// A record's latest value together with its [`Self::record_version`],
    /// both read from one stored value, so both are of one write: what a
    /// read-modify-write states as its condition. The value is handed to
    /// `read` where the store holds it, not copied.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::record_version`].
    pub fn read_versioned<R>(
        &self,
        part: Partition,
        key: &[u8],
        read: impl FnOnce(Option<(&[u8], lsm_tree::SeqNo)>) -> R,
    ) -> StorageResult<R> {
        let value = self.get_versioned_at_rest(part, key)?;
        let found = value.as_deref().map(|value| Self::revision_of(part, value));
        Ok(read(found.transpose()?))
    }

    /// The condition a write on this record names, for the engine's own
    /// catalog writers: its version, or zero for a live record whose commit
    /// is not known, which a condition matches for as long as nothing writes
    /// the record (every write gives it a known version). `None` when no live
    /// row is there. Never a version to hand a caller as the record's.
    ///
    /// # Errors
    ///
    /// [`StorageError::InvalidConfig`] for a commutative partition; a read
    /// failure.
    pub fn record_condition(
        &self,
        part: Partition,
        key: &[u8],
    ) -> StorageResult<Option<lsm_tree::SeqNo>> {
        let Some(value) = self.get_versioned_at_rest(part, key)? else {
            return Ok(None);
        };
        Ok(Some(Self::condition_of(&value)?.1))
    }

    /// A record's latest value with its [`Self::record_condition`], both of
    /// one stored value: what a catalog read-modify-write states.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::record_condition`].
    pub fn get_conditioned(
        &self,
        part: Partition,
        key: &[u8],
    ) -> StorageResult<Option<(bytes::Bytes, lsm_tree::SeqNo)>> {
        self.read_conditioned(part, key, |found| {
            found.map(|(payload, condition)| (bytes::Bytes::copy_from_slice(payload), condition))
        })
    }

    /// [`Self::get_conditioned`] handing the value to `read` where the store
    /// holds it, not copied.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::record_condition`].
    pub fn read_conditioned<R>(
        &self,
        part: Partition,
        key: &[u8],
        read: impl FnOnce(Option<(&[u8], lsm_tree::SeqNo)>) -> R,
    ) -> StorageResult<R> {
        let value = self.get_versioned_at_rest(part, key)?;
        let found = value.as_deref().map(Self::condition_of).transpose()?;
        Ok(read(found))
    }

    /// A stored record's payload and its revision, zero when not known.
    fn condition_of(value: &[u8]) -> StorageResult<(&[u8], lsm_tree::SeqNo)> {
        Ok(
            crate::engine::revision::split(value).ok_or(lsm_tree::Error::InvalidHeader(
                "a stored record is shorter than its revision stamp",
            ))?,
        )
    }

    /// The latest stored value of a record, its revision stamp included. It
    /// is read at the present, never at the revision: a record last written
    /// before the retention horizon is still the latest state.
    fn get_versioned_at_rest(
        &self,
        part: Partition,
        key: &[u8],
    ) -> StorageResult<Option<lsm_tree::UserValue>> {
        Self::check_versioned(part, key)?;
        let tree = self.tree(part)?;
        let mut buf = Vec::new();
        let Some(stored) = self.stored_key(part, key, &mut buf) else {
            return Ok(None);
        };
        Ok(tree.get(stored, lsm_tree::SeqNo::MAX)?)
    }

    /// Refuse a version asked of a record that carries none: a row of a
    /// commutative partition, or a key of the engine's own.
    fn check_versioned(part: Partition, key: &[u8]) -> StorageResult<()> {
        if !part.carries_revision() {
            return Err(StorageError::InvalidConfig(format!(
                "the {part:?} partition is merge-composed: its rows are folded from \
                 operands, so no single commit is their version"
            )));
        }
        if !crate::engine::revision::stamped(part, key) {
            return Err(StorageError::InvalidConfig(
                "a key of the engine's reserved namespace has no version".into(),
            ));
        }
        Ok(())
    }

    /// A stored record's payload and its known revision.
    ///
    /// # Errors
    ///
    /// [`StorageError::RevisionUnavailable`] when the record's original
    /// commit timestamp is not known; the value holds no stamp.
    fn revision_of(part: Partition, value: &[u8]) -> StorageResult<(&[u8], lsm_tree::SeqNo)> {
        let (payload, revision) = crate::engine::revision::split(value).ok_or(
            lsm_tree::Error::InvalidHeader("a stored record is shorter than its revision stamp"),
        )?;
        if revision == crate::engine::revision::UNKNOWN {
            return Err(StorageError::RevisionUnavailable {
                partition: part.name(),
            });
        }
        Ok((payload, revision))
    }

    /// Whether `key` was written by anything this snapshot does not already
    /// include.
    ///
    /// The bound is inclusive, unlike [`Self::has_write_after`], because a
    /// snapshot names the first seqno it does *not* see: a write landing
    /// immediately after the snapshot was taken carries exactly that number,
    /// and a strict comparison would call the one write the view certainly
    /// missed invisible. Callers that hold an oracle timestamp rather than a
    /// snapshot want the strict form; callers holding a snapshot want this.
    pub fn written_since_snapshot(
        &self,
        part: Partition,
        key: &[u8],
        snapshot: lsm_tree::SeqNo,
    ) -> StorageResult<bool> {
        self.written_between(part, key, snapshot, lsm_tree::SeqNo::MAX)
    }

    /// Whether what the snapshot `view` shows under `key` was written by
    /// anything the snapshot `earlier` does not include, a deletion too.
    ///
    /// # Errors
    ///
    /// The store could not be read.
    pub fn written_between(
        &self,
        part: Partition,
        key: &[u8],
        earlier: lsm_tree::SeqNo,
        view: lsm_tree::SeqNo,
    ) -> StorageResult<bool> {
        let tree = self.tree(part)?;
        let mut buf = Vec::new();
        let Some(stored) = self.stored_key(part, key, &mut buf) else {
            return Ok(false);
        };
        match tree.get_internal_entry(stored, view)? {
            Some(e) => Ok(e.key.seqno >= earlier),
            // Nothing live there: it was taken away since the earlier
            // snapshot if that one could still see it.
            None => Ok(self.snapshot_get(&earlier, part, key)?.is_some()),
        }
    }

    /// Check if a key has been written after the given sequence number.
    ///
    /// Returns `true` if the latest version of `key` in `part` has a seqno
    /// strictly greater than `after_seqno`. Used by OCC conflict detection:
    /// if another transaction committed a write after our start_ts,
    /// our read is stale and the transaction must abort.
    ///
    /// For deleted keys (tombstones), falls back to snapshot comparison:
    /// if key existed at `after_seqno` but is gone now, a delete happened.
    pub fn has_write_after(
        &self,
        part: Partition,
        key: &[u8],
        after_seqno: lsm_tree::SeqNo,
    ) -> StorageResult<bool> {
        let tree = self.tree(part)?;
        let mut buf = Vec::new();
        let Some(stored) = self.stored_key(part, key, &mut buf) else {
            return Ok(false);
        };
        let entry = tree.get_internal_entry(stored, lsm_tree::SeqNo::MAX)?;

        match entry {
            // Live entry with newer seqno → write detected.
            Some(e) if e.key.seqno > after_seqno => Ok(true),
            // Live entry at or before our seqno → no conflict.
            Some(_) => Ok(false),
            // No live entry (tombstone or never existed).
            // If key existed at after_seqno, a delete happened since our read.
            None => {
                let old_val = self.snapshot_get(&after_seqno, part, key)?;
                Ok(old_val.is_some())
            }
        }
    }

    /// Resolve cache eviction weight for a value in a given partition: a
    /// node record weighs what its type label's name is configured to.
    fn resolve_cache_weight(&self, cache: &TieredCache, part: Partition, value: &[u8]) -> f32 {
        // Node rows: a node's own record or a version of a temporal node;
        // the timeline's other records carry no labels to weigh by.
        if part != Partition::Node && part != Partition::NodeHistory {
            return 1.0;
        }
        if cache.label_weights_empty() {
            return 1.0;
        }
        let Some(label) = coordinode_core::graph::node::NodeRecord::labels_from_msgpack(value)
            .ok()
            .and_then(|labels| labels.first().copied())
        else {
            return 1.0;
        };
        cache.resolve_weight(label, |id| {
            let key = coordinode_core::schema::label_id::label_id_key(id);
            let name = self.get(Partition::Schema, &key).ok()??;
            String::from_utf8(name.to_vec()).ok()
        })
    }
}

/// One row read from a tree: its key and value, or the read's failure.
type StoredRow = StorageResult<(lsm_tree::UserKey, crate::engine::Payload)>;

/// Free function form of `StorageEngine::cascade_evict_endpoint` —
/// shared between the engine method and the background scanner's
/// closure. See `StorageEngine::cascade_evict_endpoint` for the
/// contract.
fn run_cascade_evict(
    endpoints: &[crate::engine::config::EndpointConfig],
    sets: &OpenSets,
    seqno: &lsm_tree::SharedSequenceNumberGenerator,
    gc_watermark: &dyn Fn(Partition) -> u64,
    endpoint_id: &str,
) -> StorageResult<CascadeReport> {
    use lsm_tree::AbstractTree;

    if !endpoints.iter().any(|e| e.id == endpoint_id) {
        return Err(StorageError::Io(format!(
            "cascade_evict_endpoint: unknown endpoint id {endpoint_id:?}"
        )));
    }

    let records = sets.system().get(Partition::Deployment).ok_or_else(|| {
        StorageError::PartitionNotFound {
            name: Partition::Deployment.name().to_string(),
        }
    })?;
    let read_seqno = seqno.get();
    // Whether `part`'s persisted routing places any of its levels on the
    // endpoint; a partition with no routing record has nothing there.
    let routed_there = |part: Partition| -> StorageResult<bool> {
        let Some(bytes) = records
            .get(routing_key_for(part), read_seqno)
            .map_err(|e| StorageError::Io(format!("get routing {}: {e}", part.name())))?
        else {
            return Ok(false);
        };
        let bytes = crate::engine::revision::payload_of(&bytes)?;
        let routing: crate::engine::routing::PartitionRouting = rmp_serde::from_slice(bytes)
            .map_err(|e| StorageError::Io(format!("decode routing for {}: {e}", part.name())))?;
        Ok(routing.endpoints_used().iter().any(|id| *id == endpoint_id))
    };

    let mut compacted_partitions = 0u32;
    for (id, tree) in sets.list() {
        let part = id.part;
        // The Schema trees stay single-tier, with no routing of their own,
        // and the consensus log is never evicted.
        if matches!(
            part,
            Partition::Schema | Partition::Deployment | Partition::Raft
        ) {
            continue;
        }
        if !routed_there(part)? {
            continue;
        }
        tracing::info!(
            endpoint = endpoint_id,
            tree = %id,
            "cascade eviction: triggering major compaction"
        );
        // The engine's GC watermark for this partition, not `SeqNo::MAX`:
        // eviction moves data between endpoints and must not collect history
        // the retention policy still holds. See `StorageEngine::major_compact`
        // for what the threshold means.
        let _maintenance = crate::engine::footprint::MaintenanceScope::enter();
        tree.major_compact(64 * 1024 * 1024, gc_watermark(part))
            .map_err(|e| StorageError::Io(format!("major compact {}: {e}", part.name())))?;
        compacted_partitions += 1;
    }

    // A `STORAGE COLUMNAR` table lands where the node partition does and
    // keeps the versions it keeps, so its tables take the same endpoint's
    // room and leave it the same way.
    #[cfg(feature = "columnar")]
    if routed_there(Partition::Node)? {
        for table in sets.table_trees() {
            // Dropped since it was listed.
            let Some(tree) = table.tree.upgrade() else {
                continue;
            };
            tracing::info!(
                endpoint = endpoint_id,
                table = %table.id,
                "cascade eviction: triggering major compaction"
            );
            let _maintenance = crate::engine::footprint::MaintenanceScope::enter();
            tree.major_compact(64 * 1024 * 1024, gc_watermark(Partition::Node))
                .map_err(|e| StorageError::Io(format!("major compact table {}: {e}", table.id)))?;
            compacted_partitions += 1;
        }
    }

    Ok(CascadeReport {
        compacted_partitions,
    })
}

/// Whether `tree` holds a record of its own: the apply coverage markers every
/// member keeps in each tree sit below the user keyspace.
fn holds_user_records(tree: &lsm_tree::AnyTree) -> bool {
    use lsm_tree::AbstractTree as _;

    let records = crate::engine::coverage::USER_KEYSPACE_START..;
    tree.range(records, lsm_tree::SeqNo::MAX, None)
        .next()
        .is_some()
}

/// Feed the backpressure thresholds to every partition tree, so the monitor's
/// per-tree verdict has something to compute against: inside lsm-tree they
/// default to OFF.
fn set_backpressure_thresholds(
    config: &StorageConfig,
    trees: &HashMap<Partition, lsm_tree::AnyTree>,
) -> StorageResult<()> {
    let thresholds = config.backpressure.to_thresholds();
    for tree in trees.values() {
        let inner = match tree {
            lsm_tree::AnyTree::Standard(t) => t,
            lsm_tree::AnyTree::Blob(bt) => &bt.index,
        };
        inner.update_runtime_config(|cfg| cfg.backpressure = thresholds)?;
    }
    Ok(())
}

/// Whether the store is owed a rebuild of a tree or of a columnar table: one
/// put on disk, or one the open's own repair left.
fn owes_rebuild(intents: &RebuildIntents, open_repairs: &[OpenRepair], sets: &OpenSets) -> bool {
    let owed = !intents.trees.is_empty()
        || !intents.tables.is_empty()
        || open_repairs.iter().any(OpenRepair::is_lossy);
    #[cfg(feature = "columnar")]
    let owed = owed
        || sets.namespace_sets().iter().any(|set| {
            let repairs = set.table_repairs().lock();
            repairs.iter().any(|repair| repair.is_lossy())
        });
    #[cfg(not(feature = "columnar"))]
    let _ = sets;
    owed
}

/// The sets an open put up: the deployment's own trees in the system set,
/// and each namespace's set it opened.
fn open_sets_of(
    trees: &HashMap<Partition, lsm_tree::AnyTree>,
    namespaces: std::collections::BTreeMap<NamespaceId, SetTrees>,
) -> Arc<OpenSets> {
    let mut system = SetTrees::new(Scope::System);
    for (&part, tree) in trees {
        system.insert(part, tree.clone());
    }
    Arc::new(OpenSets::new(
        system,
        namespaces.into_values().map(Arc::new),
    ))
}

/// The ops of one journal entry's `ops` that write namespace `namespace`'s
/// `partition` tree: a namespace partition's write follows its namespace's
/// marker, a deployment partition's is the deployment's wherever it stands.
fn ops_of_tree(ops: &[OplogOp], namespace: NamespaceId, partition: Partition) -> Vec<&OplogOp> {
    let deployment = partition.is_deployment();
    let mut current = None;
    let mut out = Vec::new();
    for op in ops {
        if let OplogOp::Namespace { id } = op {
            current = Some(*id);
            continue;
        }
        if op_partition(op) == Some(partition)
            && (deployment || current == Some(namespace.as_raw()))
        {
            out.push(op);
        }
    }
    out
}

/// Let table `table` of `set`'s namespace stop owing the report of the repair
/// an open ran on its tree, once what it lost is restored. `false` when none
/// is owed.
///
/// # Errors
///
/// The tree cannot install the version without the report.
#[cfg(feature = "columnar")]
fn acknowledge_table_repair(set: &SetTrees, table: &str) -> StorageResult<bool> {
    use lsm_tree::AbstractTree as _;
    let mut repairs = set.table_repairs().lock();
    let Some(at) = repairs.iter().position(|repair| repair.table == table) else {
        return Ok(false);
    };
    let Some(tree) = set.columnar().and_then(|registry| registry.get(table)) else {
        // A table dropped since owes nothing.
        repairs.remove(at);
        return Ok(false);
    };
    let acknowledged = tree.acknowledge_repair_report(repairs[at].report.id)?;
    repairs.remove(at);
    Ok(acknowledged)
}

/// Namespace `id`'s directory under each of `endpoints`: where its trees,
/// on whichever tier they were placed, and its tables lie.
pub(crate) fn namespace_dirs(endpoints: &[EndpointConfig], id: NamespaceId) -> Vec<PathBuf> {
    let set = Scope::Namespace(id).dir();
    endpoints
        .iter()
        .map(|endpoint| endpoint.path.join(&set))
        .collect()
}

/// Remove `dirs`, a dropped namespace's directories, through `fs`, the file
/// system its trees wrote them on. A directory that cannot be removed now (a
/// file still open on a platform that keeps it) is left for the next open,
/// which removes what a dropping namespace left.
pub(crate) fn remove_namespace_dirs(fs: &dyn lsm_tree::fs::Fs, dirs: &[PathBuf]) {
    for dir in dirs {
        if let Err(e) = remove_dir_with(fs, dir) {
            tracing::warn!(?dir, error = %e, "a dropped namespace's directory stays until the next open");
        }
    }
}

/// Have every scan opened from now on in `set`'s trees, its namespace's
/// tables included, read at most `bytes` ahead.
///
/// # Errors
///
/// A tree refuses the change; the trees before it keep the new limit.
fn retune_scan_read_ahead(set: &SetTrees, bytes: u32) -> StorageResult<()> {
    let _change = set.config_change();
    let retune = |tree: &lsm_tree::AnyTree| -> StorageResult<()> {
        let inner = match tree {
            lsm_tree::AnyTree::Standard(t) => t,
            lsm_tree::AnyTree::Blob(bt) => &bt.index,
        };
        inner.update_runtime_config(|cfg| cfg.scan_read_ahead = bytes)?;
        Ok(())
    };
    for (_, tree) in set.iter() {
        retune(tree)?;
    }
    #[cfg(feature = "columnar")]
    if let Some(registry) = set.columnar() {
        for table_id in registry.table_ids() {
            // A table dropped since the listing has no scans to retune.
            registry
                .with_live(&table_id, |tree| retune(tree))
                .transpose()?;
        }
    }
    Ok(())
}

/// The filesystem a store opens its trees on when none is configured: one
/// io_uring ring for all of them in a Linux build with the `io-uring`
/// feature, where the running kernel offers it (it does not before 5.6, or
/// where it is restricted), the plain one otherwise.
pub(crate) fn default_filesystem() -> Arc<dyn lsm_tree::fs::Fs> {
    #[cfg(all(target_os = "linux", feature = "io-uring"))]
    match lsm_tree::fs::IoUringFs::new() {
        Ok(fs) => return Arc::new(fs),
        Err(e) => tracing::warn!(
            error = %e,
            "io-uring feature enabled but io_uring is unavailable; using StdFs"
        ),
    }
    Arc::new(lsm_tree::fs::StdFs)
}

/// The filesystem every tree of a store opens on: `configured`, or the
/// default one, with what the trees grow under an endpoint with a hard limit
/// charged to its footprint before it is written. Its blocking reads are
/// marked, so a statement run in place on an asynchronous worker steps aside
/// where it would wait on a device.
fn tree_filesystem(
    configured: Option<&Arc<dyn lsm_tree::fs::Fs>>,
    footprints: &crate::engine::footprint::Footprints,
) -> Arc<dyn lsm_tree::fs::Fs> {
    let fs = configured.cloned().unwrap_or_else(default_filesystem);
    let fs: Arc<dyn lsm_tree::fs::Fs> = if footprints.is_empty() {
        fs
    } else {
        Arc::new(crate::engine::metered_fs::MeteredFs::new(
            fs,
            footprints.clone(),
        ))
    };
    Arc::new(crate::engine::blocking_fs::BlockingMarkedFs::new(fs))
}

/// Raise `seqno` so that reads at it see everything `trees` hold and none of
/// them refuses it.
///
/// A read filters strictly below its seqno, so it has to be above the
/// highest one written. That is not the whole story: a compaction that
/// collected history records a retention floor and zeroes the seqnos of the
/// rows it settled, so the highest seqno left in the tables can sit far
/// below that floor, and reads at or below the floor are refused
/// (`lsm_tree::Error::SnapshotBelowRetention`).
fn raise_seqno_past<'t>(
    seqno: &lsm_tree::SharedSequenceNumberGenerator,
    trees: impl Iterator<Item = &'t lsm_tree::AnyTree>,
) {
    let mut highest: Option<lsm_tree::SeqNo> = None;
    let mut floor: Option<lsm_tree::SeqNo> = None;
    for tree in trees {
        highest = highest.max(tree.get_highest_seqno());
        floor = floor.max(Some(tree.retention_floor()));
    }
    if let Some(max) = highest {
        seqno.fetch_max(max + 1);
    }
    // Checked, not clamped: `SeqNo::MAX` is the read-latest sentinel and
    // never a real floor, but if it ever appeared there would be no servable
    // seqno to seed, and wrapping to 0 would seed the one value guaranteed
    // to be refused.
    if let Some(first_servable) = floor.and_then(|floor| floor.checked_add(1)) {
        seqno.fetch_max(first_servable);
    }
}

/// Read, changing nothing, the member-local journal of a store at `config`,
/// which keeps a journal of its own when `journaled`; `None` for a store that
/// has none.
///
/// A store whose log is a consensus log keeps this member's own records in a
/// journal of their own, replayed before anything reads them. A store
/// with its own journal records them there instead; what an open without a
/// journal left (an offline tool, never a member: those are refused when the
/// store's own journal opens) is replayed too, and folded into the trees once
/// the store is open (`drain_local_journal`).
fn find_local_journal(
    config: &StorageConfig,
    journaled: bool,
) -> StorageResult<Option<crate::oplog::manager::FoundLog>> {
    // A received copy is read for its replicated rows alone. Its trees may
    // say which local entries the sender applied; the sender keeps those in
    // its own journal, and none of them is the receiver's to recover.
    if config.disposable {
        return Ok(None);
    }
    // A store kept in memory has nothing to recover its records from; they
    // live in its trees alone.
    let Ok(endpoint) = config.select_oplog_endpoint(0) else {
        return Ok(None);
    };
    let dir = crate::engine::local_journal::LocalJournal::dir(&endpoint.path);
    if journaled && !dir.exists() {
        return Ok(None);
    }
    crate::oplog::manager::FoundLog::read(&dir, 0).map(Some)
}

/// Run `with` on the trees local records live in: the deployment's `trees`
/// and every namespace's, each addressed by its own set.
fn over_every_set<R>(
    trees: &HashMap<Partition, lsm_tree::AnyTree>,
    namespace_sets: &std::collections::BTreeMap<NamespaceId, SetTrees>,
    with: impl FnOnce(crate::engine::local_journal::Targets<'_>) -> R,
) -> R {
    let mut system = SetTrees::new(Scope::System);
    for (&part, tree) in trees {
        system.insert(part, tree.clone());
    }
    let sets: Vec<&SetTrees> = std::iter::once(&system)
        .chain(namespace_sets.values())
        .collect();
    with(crate::engine::local_journal::Targets::new(&sets))
}

/// Settle the namespaces open once every journal is replayed and `seqno` is
/// above everything the store holds.
///
/// A replacement of an index installation cut short before its contents were
/// complete is dropped, and a retired copy still holding entries is cleared.
/// A namespace the catalog in `records` marks dropping (a drop the replay
/// brought back) is not served: its set closes and its trees go.
fn settle_namespaces(
    records: &lsm_tree::AnyTree,
    seqno: &lsm_tree::SharedSequenceNumberGenerator,
    namespace_sets: &mut std::collections::BTreeMap<NamespaceId, SetTrees>,
    table_metrics: &crate::engine::owned_metrics::TableMetrics,
    reaper: &Arc<crate::engine::namespace_reaper::Reaper>,
) -> StorageResult<()> {
    for set in namespace_sets.values() {
        if let (Some(idx), Some(installations)) = (set.get(Partition::Idx), set.installations()) {
            installations.settle(idx, seqno.next())?;
        }
    }
    for (id, record) in namespace_open::catalog_at(records, lsm_tree::SeqNo::MAX)? {
        if record.state != coordinode_core::namespace::NamespaceState::Live
            && let Some(set) = namespace_sets.remove(&id)
        {
            // Its trees close and its directories go behind the open.
            table_metrics.drop_namespace(id);
            set.retire_on_drop(reaper);
        }
    }
    Ok(())
}

/// Bring what `records` says of closed namespaces' trees in line with the
/// store as it opened, its journal replayed, and return the bound of the last
/// purge `records` carries. Every namespace with trees is among
/// `namespace_sets` now, and each of them accounted for the purged entries.
///
/// A namespace of the catalog without trees is one the replay created and no
/// entry wrote to: the record of that comes ahead of a purge taking its
/// creation. A dropped namespace needs none. Where `records` are not
/// `trusted`, as a salvage left them and nothing rebuilt them, a record in it
/// may be one removed since: all go, and no bound is taken from it.
///
/// # Errors
///
/// The records cannot be read, or the bound does not decode.
fn settle_closed_sets(
    records: &lsm_tree::AnyTree,
    seqno: &lsm_tree::SharedSequenceNumberGenerator,
    namespace_sets: &std::collections::BTreeMap<NamespaceId, SetTrees>,
    trusted: bool,
) -> StorageResult<u64> {
    if !trusted {
        for (key, _) in closed_sets::rows(records)? {
            records.remove(key, seqno.next());
        }
    }
    for (id, record) in namespace_open::catalog_at(records, lsm_tree::SeqNo::MAX)? {
        let recorded = closed_sets::recorded(records, id)?;
        if record.state != coordinode_core::namespace::NamespaceState::Live {
            if recorded {
                records.remove(closed_sets::key(id), seqno.next());
            }
        } else if !recorded && !namespace_sets.contains_key(&id) {
            records.insert(
                closed_sets::key(id),
                closed_sets::HeldSet::of_closed().encode()?,
                seqno.next(),
            );
        }
    }
    if !trusted {
        return Ok(0);
    }
    let base = coverage::read_base(records, Domain::Journal)?;
    crate::engine::local_journal::recorded_bound(
        base.as_ref()
            .map(|(next, payload)| (*next, payload.as_slice())),
    )
}

/// Open the tiered cache `cache` configures. A layer under a capped endpoint
/// is reserved first; one that does not fit, or does not open, leaves the
/// cache off, which costs reads their cache and loses nothing.
fn open_tiered_cache(
    cache: &crate::cache::config::TieredCacheConfig,
    footprints: &crate::engine::footprint::Footprints,
) -> Option<TieredCache> {
    if !cache.is_enabled() {
        return None;
    }
    if let Err(e) = reserve_cache_layers(cache, footprints) {
        tracing::warn!(error = %e, "tiered cache does not fit a hard limit, continuing without");
        return None;
    }
    match TieredCache::open(cache) {
        Ok(cache) => Some(cache),
        Err(e) => {
            release_cache_layers(cache, footprints);
            tracing::warn!(error = %e, "tiered cache failed to open, continuing without");
            None
        }
    }
}

/// The capacity report of `endpoints`, starting from the footprints, which
/// were measured from them at the open, before the first scan tick.
fn capacity_at_open(
    endpoints: &[EndpointConfig],
    footprints: &crate::engine::footprint::Footprints,
) -> crate::engine::capacity::CapacityTracker {
    let tracker = crate::engine::capacity::CapacityTracker::new(endpoints);
    for footprint in footprints.iter() {
        if let Some(usage) = tracker.get(footprint.id()) {
            usage
                .used_bytes
                .store(footprint.charged(), std::sync::atomic::Ordering::Release);
        }
    }
    tracker
}

/// Publish each partition's footprint: the live version (in-window key
/// versions included, so this is where the retention window shows) next to
/// what is on disk beside it. A folder walk, sampled on the capacity-scan
/// cadence whether or not any endpoint has a capacity limit.
fn publish_footprint(trees: &[(TreeId, lsm_tree::AnyTree)]) {
    // One series per partition, summed over the sets holding one, so the
    // label set does not grow with the namespaces.
    let mut by_partition: HashMap<Partition, (u64, u64)> = HashMap::new();
    for (id, tree) in trees {
        match crate::engine::retention_stats::retained_history(tree) {
            Ok(history) => {
                let sums = by_partition.entry(id.part).or_insert((0, 0));
                // Bytes on the endpoints' disks: far below u64::MAX.
                sums.0 += history.live_bytes;
                sums.1 += history.retained_bytes;
            }
            Err(e) => {
                tracing::warn!(tree = %id, error = %e, "retained-history scan failed");
            }
        }
    }
    for (part, (live, retained)) in by_partition {
        metrics::gauge!("coordinode_storage_live_bytes", "partition" => part.name())
            .set(live as f64);
        metrics::gauge!(
            "coordinode_storage_retained_history_bytes",
            "partition" => part.name()
        )
        .set(retained as f64);
    }
}

/// Publish what each partition tree's reads and compactions cost, as its own
/// metrics count it: the bytes reads load, decode and copy, the useful and
/// incidental payload of projected scans, the block cache hit ratio, and the
/// bytes compactions read, wrote, carried without decoding and relocated.
#[cfg(feature = "lsm-metrics")]
fn publish_tree_metrics(trees: &[(TreeId, lsm_tree::AnyTree)]) {
    use lsm_tree::AbstractTree;

    // Summed over the sets holding a partition, so the label set does not
    // grow with the namespaces; the hit ratio is the one of the partition's
    // busiest tree.
    let mut sums: HashMap<(&'static str, &'static str), u64> = HashMap::new();
    let mut hit_ratio: HashMap<&'static str, (u64, f64)> = HashMap::new();
    for (id, tree) in trees {
        let m = tree.metrics();
        let name = id.part.name();
        let work = m.compaction_work_measured();
        let read = m.bytes_read();
        let busiest = hit_ratio.entry(name).or_insert((0, 0.0));
        if read >= busiest.0 {
            *busiest = (read, m.block_cache_hit_rate());
        }
        for (metric, value) in [
            ("coordinode_storage_read_bytes_total", m.bytes_read()),
            ("coordinode_storage_decoded_bytes_total", m.bytes_decoded()),
            ("coordinode_storage_copied_bytes_total", m.bytes_copied()),
            (
                "coordinode_storage_scan_useful_bytes_total",
                m.payload_bytes_useful(),
            ),
            (
                "coordinode_storage_scan_incidental_bytes_total",
                m.payload_bytes_incidental(),
            ),
            ("coordinode_storage_compaction_read_bytes_total", work.read),
            (
                "coordinode_storage_compaction_written_bytes_total",
                work.written,
            ),
            (
                "coordinode_storage_compaction_carried_bytes_total",
                work.carried,
            ),
            (
                "coordinode_storage_blob_relocated_bytes_total",
                m.blob_bytes_relocated(),
            ),
        ] {
            // Counts of bytes: far below u64::MAX summed.
            *sums.entry((metric, name)).or_insert(0) += value;
        }
    }
    for ((metric, name), value) in sums {
        metrics::counter!(metric, "partition" => name).absolute(value);
    }
    for (name, (_, ratio)) in hit_ratio {
        metrics::gauge!("coordinode_storage_block_cache_hit_ratio", "partition" => name).set(ratio);
    }
}

/// Publish the stored nodes per label (`coordinode_graph_nodes_total`), from
/// the counters the write path keeps on the same transaction as the nodes:
/// one read per label of each namespace, summed per label name so the series
/// do not grow with the namespaces, sampled on the capacity-scan cadence.
/// The sample replaces the last one, and a label with no node left is not in
/// it. A counter below zero is not published; no sequence of committed
/// writes leaves one. A scan that fails keeps the last sample.
fn publish_label_counts(
    sets: &OpenSets,
    seqno: &lsm_tree::SharedSequenceNumberGenerator,
    published: &crate::engine::owned_metrics::NodeCounts,
) {
    use coordinode_core::graph::stats::LABEL_KEY_PREFIX;
    use lsm_tree::{AbstractTree, Guard as _};

    let mut counts: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    for namespace in sets.namespace_ids() {
        let Some(tree) = sets.tree(TreeId::namespace(namespace, Partition::Counter)) else {
            continue;
        };
        for guard in tree.prefix(LABEL_KEY_PREFIX, seqno.get(), None) {
            let (key, value) = match guard.into_inner() {
                Ok(kv) => kv,
                Err(e) => {
                    tracing::warn!(error = %e, "label counter scan failed");
                    return;
                }
            };
            let Ok(label) = std::str::from_utf8(&key[LABEL_KEY_PREFIX.len()..]) else {
                continue;
            };
            match crate::engine::merge::decode_counter(&value) {
                // A label with no node left has no series.
                Ok(0) => {}
                Ok(count) if count > 0 => {
                    // Positive, so the cast is exact; nodes of a store sum far
                    // below u64::MAX.
                    *counts.entry(label.to_owned()).or_insert(0) += count as u64;
                }
                Ok(count) => {
                    tracing::warn!(label, count, "label counter below zero; not published");
                }
                Err(e) => {
                    tracing::warn!(label, error = %e, "label counter does not decode");
                }
            }
        }
    }
    published.replace(counts);
}

/// Free function form of `StorageEngine::refresh_capacity` — the
/// scan + persist + auto-cascade pipeline. Pulled out of the method
/// so the background `CapacityScanner` can drive it via a closure
/// without needing an `Arc<StorageEngine>` (which would create a
/// reference cycle with the scanner field).
///
/// `cascade_fn` is the cascade-eviction callback. The engine method
/// passes `|id| self.cascade_evict_endpoint(id)`; the scanner closure
/// passes a snapshot-based callback (see `finish_open`).
fn run_capacity_refresh<F>(
    capacity: &crate::engine::capacity::CapacityTracker,
    endpoints: &[crate::engine::config::EndpointConfig],
    trees: &[(TreeId, lsm_tree::AnyTree)],
    footprints: &crate::engine::footprint::Footprints,
    mut cascade_fn: F,
) where
    F: FnMut(&str) -> StorageResult<CascadeReport>,
{
    let endpoint_paths: std::collections::BTreeMap<String, PathBuf> = endpoints
        .iter()
        .map(|ep| (ep.id.clone(), ep.path.clone()))
        .collect();
    capacity.refresh(&endpoint_paths, footprints);
    publish_footprint(trees);

    // Auto-cascade pass: any endpoint at Emergency severity with
    // `CascadeEvict` strategy triggers a cascade eviction. The
    // tracing log of the threshold crossing (emitted from
    // `CapacityTracker::refresh`) immediately precedes the eviction's
    // tracing log because both fire in this single function call.
    for (id, usage) in capacity.iter() {
        use crate::engine::capacity::CapacitySeverity;
        use crate::engine::config::HardLimitStrategy;
        // Auto-cascade fires at ≥95% per the storage-stack hard-limit
        // table: Emergency (95-99%) AND Full (100%+) both warrant
        // eviction. Limiting to Emergency-only would miss the common
        // case where writes burst past 100% within one scan interval
        // and severity jumps Normal → Full directly without a
        // visible Emergency band.
        if matches!(usage.strategy, HardLimitStrategy::CascadeEvict)
            && matches!(
                usage.severity(),
                CapacitySeverity::Emergency | CapacitySeverity::Full
            )
        {
            let id = id.to_string();
            metrics::counter!(
                "endpoint_cascade_events_total",
                "endpoint_id" => id.clone(),
            )
            .increment(1);
            if let Err(e) = cascade_fn(&id) {
                tracing::warn!(
                    endpoint = %id,
                    error = %e,
                    "auto cascade eviction failed",
                );
            }
        }
    }
}

/// Charge `budget`, when there is one, for `slots` slots of `slot` bytes
/// about to be allocated, held while the returned charge lives. A count past
/// memory asks for more than any limit, and is refused.
pub(crate) fn reserve_slots(
    budget: Option<&coordinode_core::budget::QueryBudget>,
    slots: usize,
    slot: usize,
) -> Result<Option<coordinode_core::budget::MemoryCharge<'_>>, coordinode_core::budget::BudgetStop>
{
    let Some(budget) = budget else {
        return Ok(None);
    };
    let bytes = slots
        .checked_mul(slot)
        .and_then(|bytes| u64::try_from(bytes).ok())
        .unwrap_or(u64::MAX);
    budget.reserve(bytes).map(Some)
}

/// The lists the tree keeps for the keys of one batched read, paid for by the
/// batch. Not the blocks it reads: those are the cache's.
struct TreeReadLists<'b> {
    paid: Option<coordinode_core::budget::MemoryCharge<'b>>,
    /// What of it the read alone needs.
    while_reading: u64,
}

impl<'b> TreeReadLists<'b> {
    /// Per key, the one it answers by, which lives on past the read.
    const ANSWER: usize = core::mem::size_of::<Option<lsm_tree::UserValue>>();
    /// Per key, the one the tree gathers them in.
    const KEY: usize = core::mem::size_of::<&[u8]>();
    /// Per key while more than [`Self::ONE_BY_ONE`] are read, at most: the
    /// version found (its key and value, sequence number and kind) and its
    /// places among those the memtables did not answer. An estimate from
    /// above, not the tree's layout: a batch they answer whole takes less.
    const READING: usize = core::mem::size_of::<(lsm_tree::UserKey, lsm_tree::UserValue)>()
        + 2 * core::mem::size_of::<u64>()
        + core::mem::size_of::<usize>()
        + core::mem::size_of::<(usize, u64)>();
    /// So many keys are looked up each on its own, with no such lists.
    const ONE_BY_ONE: usize = 2;

    /// Charge `budget`, when there is one, for those of `keys` keys.
    fn reserve(
        budget: Option<&'b coordinode_core::budget::QueryBudget>,
        keys: usize,
    ) -> Result<Self, coordinode_core::budget::BudgetStop> {
        let batch = keys > Self::ONE_BY_ONE;
        let slot = Self::ANSWER + Self::KEY + if batch { Self::READING } else { 0 };
        let paid = reserve_slots(budget, keys, slot)?;
        // The place of a key or two is not worth a step of its own: it is
        // given back with the answers.
        let reading = if batch { slot - Self::ANSWER } else { 0 };
        Ok(Self {
            paid,
            // Less than what was just reserved.
            while_reading: (keys * reading) as u64,
        })
    }

    /// Give back what the read alone needed, now that it is over.
    fn read(&mut self) {
        if let Some(paid) = &mut self.paid
            && self.while_reading > 0
        {
            paid.shrink(core::mem::take(&mut self.while_reading));
        }
    }
}

/// A value as the store holds it, handed to a reader that decides what to
/// copy of it: the tiered cache's own, or a view into a block the tree read.
/// Neither is the reader's memory; what the reader keeps, it copies.
#[derive(Debug, Clone, Copy)]
pub enum StoredValue<'a> {
    /// Held by the tiered cache, which keeps no revision.
    Cached(&'a bytes::Bytes),
    /// A view into the block the tree read it from, and the revision stored
    /// with it ([`crate::engine::revision::UNKNOWN`] when it names none).
    Tree(&'a [u8], u64),
}

impl<'a> StoredValue<'a> {
    /// The value's bytes, in place.
    pub fn as_bytes(self) -> &'a [u8] {
        match self {
            Self::Cached(bytes) => bytes,
            Self::Tree(value, _) => value,
        }
    }

    /// The timestamp of the commit that wrote the value, or
    /// [`crate::engine::revision::UNKNOWN`] when what holds it does not say.
    pub fn revision(self) -> u64 {
        match self {
            Self::Cached(_) => crate::engine::revision::UNKNOWN,
            Self::Tree(_, revision) => revision,
        }
    }

    /// The value as bytes of its own: the cache's shared, a tree value
    /// copied.
    pub fn to_bytes(self) -> bytes::Bytes {
        match self {
            Self::Cached(bytes) => bytes.clone(),
            Self::Tree(value, _) => bytes::Bytes::copy_from_slice(value),
        }
    }
}

/// Outcome of one cascade-eviction invocation.
///
/// `compacted_partitions` is the number of trees on which a major
/// compaction was fired in response to the eviction request: partition
/// trees whose routing uses the endpoint, and `STORAGE COLUMNAR` table
/// trees when the node partition's routing does. A value of zero means
/// the named endpoint held no data of any tree, which is a valid no-op
/// (e.g. the operator named a hot-only endpoint but nothing had been
/// flushed to it yet).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CascadeReport {
    /// Count of trees, partitions' and columnar tables', whose major
    /// compaction was triggered.
    pub compacted_partitions: u32,
}

/// Encode a routing-metadata key for the Schema partition.
///
/// Key format: `meta:routing:<partition_name>` — colon-prefixed so the
/// existing `schema:`-prefixed keys do not collide with routing
/// metadata. Schema partition's docstring reserves the `schema:`
/// namespace; `meta:` is the canonical namespace for engine-level
/// configuration metadata.
fn routing_key_for(partition: Partition) -> Vec<u8> {
    format!("meta:routing:{}", partition.name()).into_bytes()
}

/// Load the persisted [`PartitionRouting`] for a partition from
/// the deployment's records, or initialise (compute default + persist) on
/// first open against this endpoint set.
///
/// **Validation:** persisted routings are validated against the current
/// `endpoints` list. If a previously-referenced endpoint id is missing,
/// returns [`StorageError::Io`] wrapping a `RoutingError::UnknownEndpoint` —
/// the operator removed an endpoint that still hosts SSTs, and continuing
/// would orphan that data when lsm-tree's recovery scan misses it. One that
/// has been declared volatile since is refused the same way: the tables on it
/// have no other copy.
///
/// **Persistence format:** MessagePack via `rmp_serde::to_vec` /
/// `from_slice`, matching the rest of the storage layer's serialisation
/// conventions (oplog, WAL records, document snapshots).
///
/// `relocated`: the store's tables were gathered into `endpoints` from
/// another layout, so the persisted routing is replaced by the default.
fn load_or_init_partition_routing(
    records: &lsm_tree::AnyTree,
    seqno: &lsm_tree::SharedSequenceNumberGenerator,
    endpoints: &[EndpointConfig],
    partition: Partition,
    relocated: bool,
) -> StorageResult<PartitionRouting> {
    let key = routing_key_for(partition);
    match persisted_partition_routing(records, seqno.get(), endpoints, partition, relocated)? {
        Some(routing) => Ok(routing),
        None => {
            // First open against this endpoint set, or a relocated store:
            // compute default, persist, return.
            let routing = PartitionRouting::default_for_endpoints(endpoints);
            let encoded = rmp_serde::to_vec(&routing).map_err(|e| {
                StorageError::Io(format!(
                    "encode default routing for {}: {e}",
                    partition.name()
                ))
            })?;
            let write_seqno = seqno.next();
            let mut batch = lsm_tree::WriteBatch::with_capacity(1);
            batch.insert(
                key.as_slice(),
                crate::engine::revision::stored(Partition::Deployment, &key, &encoded, write_seqno)
                    .map_err(|e| {
                        StorageError::Io(format!("encode routing for {}: {e}", partition.name()))
                    })?,
            );
            lsm_tree::AbstractTree::apply_batch(records, batch, write_seqno).map_err(|e| {
                StorageError::Io(format!("persist routing for {}: {e}", partition.name()))
            })?;
            tracing::info!(
                partition = partition.name(),
                endpoints = ?routing.endpoints_used(),
                "initialised default per-LSM-level routing"
            );
            Ok(routing)
        }
    }
}

/// The routing `records` holds for `partition` at `seqno`, validated against
/// `endpoints`; `None` when none is recorded, or when the store was
/// `relocated` and its record no longer names where its tables lie. Nothing
/// is written.
///
/// # Errors
///
/// The record cannot be read or decoded, or names an endpoint `endpoints`
/// lacks or declares volatile beside one that keeps data.
pub(crate) fn persisted_partition_routing(
    records: &lsm_tree::AnyTree,
    seqno: lsm_tree::SeqNo,
    endpoints: &[EndpointConfig],
    partition: Partition,
    relocated: bool,
) -> StorageResult<Option<PartitionRouting>> {
    use lsm_tree::AbstractTree;
    if relocated {
        return Ok(None);
    }
    let Some(bytes) = records
        .get(routing_key_for(partition), seqno)
        .map_err(|e| StorageError::Io(format!("get routing for {}: {e}", partition.name())))?
    else {
        return Ok(None);
    };
    let bytes = crate::engine::revision::payload_of(&bytes)?;
    let routing: PartitionRouting = rmp_serde::from_slice(bytes).map_err(|e| {
        StorageError::Io(format!(
            "decode persisted routing for {}: {e}",
            partition.name()
        ))
    })?;
    routing
        .validate(endpoints)
        .map_err(|e| StorageError::Io(e.to_string()))?;
    Ok(Some(routing))
}

/// A running repair of one partition, from the step that announces it to
/// its finish ([`StorageEngine::begin_partition_rebuild`],
/// [`StorageEngine::finish_raft_rebuild`]): held while it runs, so no other
/// repair or clear of the partition starts, and released when it ends.
/// Dropped without its finish, the repair failed: the partition stays owed
/// a repair, and the next one may start.
#[must_use = "the repair runs while this is held, and ends with its finish"]
pub struct PartitionRepair<'e> {
    engine: &'e Deployment,
    tree: TreeId,
    /// The set of trees, held alone by a rebuild from a checkpoint until its
    /// result is installed: no capture pins its tree half rebuilt.
    _alone: Option<crate::engine::tree_set::TreeSetExclusive<'e>>,
}

impl PartitionRepair<'_> {
    /// The partition under repair.
    pub fn partition(&self) -> Partition {
        self.tree.part
    }

    /// The tree under repair.
    pub fn tree(&self) -> TreeId {
        self.tree
    }
}

impl Drop for PartitionRepair<'_> {
    fn drop(&mut self) {
        self.engine.repairs.lock().running.remove(&self.tree);
    }
}

/// The trees under repair, those whose repair runs now, and how many repairs
/// of each tree have begun ([`Deployment::enter_repair`]); and the trees that
/// have back what the open's repair of them lost.
#[derive(Debug, Default)]
pub(crate) struct RepairMarks {
    under: rustc_hash::FxHashSet<TreeId>,
    running: rustc_hash::FxHashSet<TreeId>,
    begun: rustc_hash::FxHashMap<TreeId, u64>,
    restored: rustc_hash::FxHashSet<TreeId>,
}

impl RepairMarks {
    /// The scope of a flush of tree `id` made by whoever does not repair it:
    /// while the tree is under repair, a refused repair's included, its
    /// memtables hold rows the repair put there, which take only the room
    /// admitted writes leave, whoever writes them out. The marks are held
    /// for the look alone.
    pub(crate) fn beside_promises(
        marks: &parking_lot::Mutex<Self>,
        id: TreeId,
    ) -> Option<crate::engine::footprint::MaintenanceScope> {
        let under = marks.lock().under.contains(&id);
        under.then(crate::engine::footprint::MaintenanceScope::enter)
    }
}

/// Why one log entry of a cut's continuation was not taken.
pub(crate) enum EntryOutcome {
    /// It does not fit what is left of the read's budget.
    NoRoom,
    /// Its frame does not hold together: a purge or a rewrite raced the read,
    /// or the bytes are damaged.
    Unreadable,
    /// Reading it failed.
    Failed(StorageError),
}

/// The position of the next unit of entry `index`, `sub` counting them.
fn next_unit(
    index: u64,
    sub: &mut u32,
) -> Result<coordinode_core::txn::operation::LogPosition, EntryOutcome> {
    let position = coordinode_core::txn::operation::LogPosition { index, sub: *sub };
    *sub = sub.checked_add(1).ok_or_else(|| {
        EntryOutcome::Failed(StorageError::Serialization(format!(
            "entry {index} carries over 2^32 units"
        )))
    })?;
    Ok(position)
}

/// The unit in `frame` as a reader of rows decodes it within what is left of
/// `pool`, and the bytes its operations own.
fn decode_unit_rows(
    frame: &[u8],
    pool: &crate::engine::fixed_cut::EntryPool,
) -> Result<(coordinode_core::txn::proposal::RaftProposal, usize), EntryOutcome> {
    use coordinode_core::txn::frame::{FrameError, decode_proposal_rows};
    decode_proposal_rows(frame, &pool.decode_limits()).map_err(|e| match e {
        FrameError::OverLimit { .. } => EntryOutcome::NoRoom,
        e => EntryOutcome::Failed(e.into()),
    })
}

/// Keep from `pool` what a decoded unit holds: its operations, of the
/// capacity decoded, and the `expanded` bytes they own. Within the decode
/// bounds.
fn keep_decoded(
    mutations: &Vec<Mutation>,
    expanded: usize,
    pool: &mut crate::engine::fixed_cut::EntryPool,
) -> Result<(), EntryOutcome> {
    let held = (mutations.capacity() * core::mem::size_of::<Mutation>()) as u64 + expanded as u64;
    if pool.retain(held) {
        Ok(())
    } else {
        Err(EntryOutcome::NoRoom)
    }
}

/// A unit's markers name more than one namespace.
struct SeveralNamespaces;

impl SeveralNamespaces {
    /// What an entry holding such a unit is refused for carrying.
    const WHAT: &str = "a unit of several namespaces";
}

/// The namespace the markers of a unit's `mutations` name; `None` without
/// one.
fn namespace_named_by(mutations: &[Mutation]) -> Result<Option<NamespaceId>, SeveralNamespaces> {
    let mut namespace = None;
    for m in mutations {
        if let Mutation::Namespace(named) = m {
            match namespace {
                Some(known) if known != *named => return Err(SeveralNamespaces),
                _ => namespace = Some(*named),
            }
        }
    }
    Ok(namespace)
}

/// Make room in `units` for one more, taken from `pool` before it is
/// allocated.
fn grow_batch<U>(
    units: &mut Vec<U>,
    pool: &mut crate::engine::fixed_cut::EntryPool,
) -> Result<(), EntryOutcome> {
    if units.len() == units.capacity() {
        let more = units.capacity().max(4);
        if !pool.grow((more * core::mem::size_of::<U>()) as u64) {
            return Err(EntryOutcome::NoRoom);
        }
        units.reserve_exact(more);
    }
    Ok(())
}

/// What the raw op `op`, of `namespace` as the marker before it names it,
/// changes inside `scope`; `None` when it changes nothing there. A raw data
/// op carries no commit timestamp of its own to decide against a cut's view
/// by: inside the scope it cannot be carried, outside it touches nothing
/// handed over.
fn raw_change_inside(
    scope: &crate::engine::fixed_cut::CutScope,
    op: &crate::oplog::OplogOpRef<'_>,
    namespace: Option<NamespaceId>,
) -> Option<&'static str> {
    use crate::oplog::OplogOpRef;
    // Whether the partition of `tag` is the scope's; `None` for one this
    // build does not know, which may be.
    let of_scope = |tag: u8| {
        crate::placement::partition_from_wire_tag(tag)
            .map(|partition| partition == scope.partition() && !scope.names_other(namespace))
    };
    match op {
        OplogOpRef::Insert { partition, key, .. }
        | OplogOpRef::Delete { partition, key }
        | OplogOpRef::Merge { partition, key, .. } => of_scope(*partition)
            .is_none_or(|of_scope| of_scope && scope.holds_key(key))
            .then_some("a raw row write"),
        OplogOpRef::RemoveRange {
            partition,
            start,
            end,
        } => of_scope(*partition)
            .is_none_or(|of_scope| of_scope && scope.meets_range(start, end))
            .then_some("a raw range delete"),
        // Index entries: a row scope never holds the index partition.
        // Columnar rows live in their tables' own trees, outside every
        // partition.
        OplogOpRef::Derive { .. } | OplogOpRef::ColumnarInsert { .. } => None,
        // Framing: a gap fill, a log truncation, and a group log entry's
        // envelope, which holds its closing bound or a membership change;
        // its proposals follow it as units.
        OplogOpRef::Noop | OplogOpRef::RaftTruncation { .. } | OplogOpRef::RaftEntry { .. } => None,
        // Read by the caller: a unit's rows carry their own timestamp, a
        // marker names what `namespace` is.
        OplogOpRef::Unit { .. } | OplogOpRef::Namespace { .. } => None,
    }
}

/// The events of the unit at `position` inside `scope`, numbered over its
/// whole projection. Only those are built, each kept within `pool` as it is
/// handed over. `None` for rows without the context their meaning is read
/// by: a consumer of rows applies them; one of events is told.
fn events_inside(
    scope: &crate::engine::fixed_cut::CutScope,
    position: coordinode_core::txn::operation::LogPosition,
    mutations: &[Mutation],
    pool: &mut crate::engine::fixed_cut::EntryPool,
) -> Result<Option<crate::engine::fixed_cut::CutEvents>, EntryOutcome> {
    use crate::engine::change_feed::{
        Delivery, ProjectStop, Take, event_heap_bytes, owned_event, project_within,
    };
    let mut events = Vec::new();
    let mut no_room = false;
    // The ordinal after the last event handed over: short of the unit's
    // count when its working state ran out of room.
    let mut through = 0u32;
    let projection = project_within(mutations, 0, pool, |event, pool| {
        through = event.ordinal + 1;
        if !scope.holds_target(&event.target) {
            return Take::More;
        }
        // The list's room and the event's, taken before they are allocated.
        if !keep_event_slot(&mut events, pool) || !pool.retain(event_heap_bytes(&event)) {
            no_room = true;
            return Take::Enough;
        }
        events.push(owned_event(position, &event, Delivery::Apply));
        Take::More
    });
    match projection {
        _ if no_room => Err(EntryOutcome::NoRoom),
        Ok(projected) if through < projected => Err(EntryOutcome::NoRoom),
        Ok(projected) => Ok(Some(crate::engine::fixed_cut::CutEvents {
            events,
            projected,
        })),
        Err(ProjectStop::NoRoom) => Err(EntryOutcome::NoRoom),
        Err(ProjectStop::Projection(_)) => Ok(None),
    }
}

/// Make room in `events` for one more, kept from `pool` with the unit that
/// holds them; `false` when it does not fit. Not
/// [`grow_within`](crate::engine::change_feed::grow_within): that takes the
/// memory of working state, which the pool does not count as kept.
fn keep_event_slot(
    events: &mut Vec<crate::engine::change_feed::ChangeEvent>,
    pool: &mut crate::engine::fixed_cut::EntryPool,
) -> bool {
    if events.len() < events.capacity() {
        return true;
    }
    let slot = core::mem::size_of::<crate::engine::change_feed::ChangeEvent>() as u64;
    let old = events.capacity();
    let new = old.max(2) * 2;
    if !pool.retain(new as u64 * slot) {
        return false;
    }
    events.reserve_exact(new - events.len());
    pool.unretain(old as u64 * slot);
    true
}

/// Leave in a unit's `mutations` only its rows inside `scope`, in place: no
/// second list is built.
fn keep_rows_inside(
    scope: &crate::engine::fixed_cut::CutScope,
    mutations: &mut Vec<Mutation>,
    pool: &mut crate::engine::fixed_cut::EntryPool,
) -> Result<(), EntryOutcome> {
    let mut no_room = false;
    mutations.retain_mut(|m| match m {
        Mutation::Put { partition, key, .. }
        | Mutation::Delete { partition, key }
        | Mutation::Merge { partition, key, .. } => scope.holds_row(*partition, key),
        // Only the part inside the scope: the rest deletes rows the
        // consumer does not hold. Bounds that change are copied once their
        // room is taken from the pool: a clipped bound can be longer than
        // the one it replaces.
        Mutation::RemoveRange {
            partition,
            start,
            end,
        } => {
            if !scope.holds_partition(*partition) {
                return false;
            }
            let Some((lo, hi)) = scope.clip_range(start, end) else {
                return false;
            };
            if (lo, hi) == (start.as_slice(), end.as_slice()) {
                return true;
            }
            if no_room || !pool.retain((lo.len() + hi.len()) as u64) {
                no_room = true;
                return false;
            }
            let (lo, hi) = (lo.to_vec(), hi.to_vec());
            *start = lo;
            *end = hi;
            true
        }
        // Its effects land in the schema partition, which no row scope is.
        Mutation::Command(_) => false,
        // Index entries, in the index partition.
        Mutation::Derive(_) => false,
        // Decides the unit, already read as refused or not.
        Mutation::Operation(_) | Mutation::Actor(_) => false,
        // What the rows mean, not a row: a copy of rows applies none.
        Mutation::Effects(_) => false,
        // In its table's own tree, outside every partition.
        Mutation::TableRow { .. } => false,
        // Names the namespace of the rows after it: kept with them.
        Mutation::Namespace(_) => true,
    });
    if no_room {
        Err(EntryOutcome::NoRoom)
    } else {
        Ok(())
    }
}

/// A read of a log's entries within a budget: where it stands and what it
/// may still take.
struct LogRead<'b> {
    budget: &'b coordinode_core::budget::QueryBudget,
    /// What the units read so far keep, and `reader`.
    charge: coordinode_core::budget::MemoryCharge<'b>,
    /// What the reading itself holds, whatever it reads.
    reader: u64,
    /// The next entry to take, and the end of what is confirmed.
    next: u64,
    until: u64,
    taken: usize,
    max_entries: usize,
}

impl LogRead<'_> {
    fn wants_more(&self) -> bool {
        self.next < self.until && self.taken < self.max_entries
    }

    /// Take the entries `frames` holds from the next one on, up to the first
    /// that cannot be read here. `false` when one no longer fits the budget:
    /// a later read with more room takes it.
    ///
    /// # Errors
    ///
    /// [`StorageError::Budget`] when the read's first entry does not fit on
    /// its own; a failure to read the segment or to turn an entry into units.
    fn take_segment<U>(
        &mut self,
        frames: &mut crate::oplog::segment::FrameCursor,
        units: &mut Vec<U>,
        units_of: &mut impl FnMut(
            &crate::oplog::OplogEntryRef<'_>,
            &mut crate::engine::fixed_cut::EntryPool,
            &mut Vec<U>,
        ) -> Result<(), EntryOutcome>,
    ) -> StorageResult<bool> {
        use crate::oplog::segment::Peeked;
        while let Peeked::Frame { len, index, ops } = frames.peek()? {
            if index < self.next {
                frames.skip();
                continue;
            }
            if index > self.next || !self.wants_more() {
                break;
            }
            match self.take_entry(frames, len, ops, units, units_of) {
                Ok(()) => {
                    self.next = index + 1;
                    self.taken += 1;
                }
                Err(EntryOutcome::NoRoom) if self.taken > 0 => return Ok(false),
                Err(EntryOutcome::NoRoom) => {
                    self.charge.shrink(self.reader);
                    return Err(StorageError::Budget(self.budget.out_of_memory(0)));
                }
                Err(EntryOutcome::Unreadable) => break,
                Err(EntryOutcome::Failed(e)) => return Err(e),
            }
        }
        Ok(true)
    }

    /// Read the entry `frames` stands at, the next one, of `len` payload
    /// bytes and `ops` operations, and append its units to `units`; on a
    /// failure `units` holds none of it.
    fn take_entry<U>(
        &mut self,
        frames: &mut crate::oplog::segment::FrameCursor,
        len: u64,
        ops: u64,
        units: &mut Vec<U>,
        units_of: &mut impl FnMut(
            &crate::oplog::OplogEntryRef<'_>,
            &mut crate::engine::fixed_cut::EntryPool,
            &mut Vec<U>,
        ) -> Result<(), EntryOutcome>,
    ) -> Result<(), EntryOutcome> {
        // The entry's working memory, taken before anything of it is read:
        // what the budget has left, its payload and its list of operations
        // out of it first. What is not spent returns.
        let room = self.budget.memory_left();
        let envelope = ops
            .checked_mul(core::mem::size_of::<crate::oplog::OplogOpRef<'_>>() as u64)
            .and_then(|bytes| bytes.checked_add(len))
            .filter(|envelope| *envelope <= room)
            .ok_or(EntryOutcome::NoRoom)?;
        if let Err(refused) = self.charge.grow(room) {
            // Taken by another part of the budget meanwhile.
            return Err(if self.taken == 0 {
                EntryOutcome::Failed(StorageError::Budget(refused))
            } else {
                EntryOutcome::NoRoom
            });
        }
        let mut pool = crate::engine::fixed_cut::EntryPool::new(room - envelope);
        let start = units.len();
        let outcome = match frames.read_payload().map_err(EntryOutcome::Failed)? {
            Some(payload) => match crate::oplog::OplogEntryRef::decode(&payload) {
                Ok(entry) if entry.index == self.next => units_of(&entry, &mut pool, units),
                _ => Err(EntryOutcome::Unreadable),
            },
            None => Err(EntryOutcome::Unreadable),
        };
        if outcome.is_ok() {
            // The payload and the operation list are gone; the units and
            // the room they grew the batch by stay.
            self.charge.shrink(room - pool.kept());
        } else {
            units.truncate(start);
            // Only the batch's grown room stays.
            self.charge.shrink(room - pool.grown());
        }
        outcome
    }
}

/// Why the entry `next`, below the confirmed end `until` of the log in
/// `dirs`, was not read from the segment that should hold it: the segment
/// ends before it, purged meanwhile, or unreadable.
fn confirmed_entry_missing(dirs: &[PathBuf], next: u64, until: u64) -> StorageError {
    match crate::oplog::tailer::segment_holding(dirs, next) {
        Ok((_, Some(_))) => StorageError::Io(format!(
            "the log holds entry {next}, below its confirmed end {until}, but it cannot be read"
        )),
        Ok((first, None)) => StorageError::RetentionLost {
            requested: next,
            first_retained: first.unwrap_or(until),
        },
        Err(e) => e,
    }
}

/// The path of the segment a continuation read holds while it reads it: no
/// longer than a path the operating system takes.
const READER_PATH_ROOM: u64 = 4 << 10;

/// Flush all active memtables to SST on clean shutdown.
///
/// coordinode-lsm-tree has no WAL: data in the active memtable is lost if
/// the process exits without flushing. `Drop` performs a best-effort flush
/// so that data written without an explicit `persist()` call still survives
/// a clean shutdown (drop at end of scope, e.g. in tests or graceful server
/// restart). Errors are silently ignored — this is a best-effort safety net,
/// not a crash-recovery guarantee.
///
/// # Drop ordering
///
/// 1. Stop `FlushManager` — joins monitor + worker threads.
/// 2. Stop `CompactionScheduler` — joins monitor + worker threads.
/// 3. Stop the journal flusher, which syncs the journal's tail.
/// 4. Flush active memtables: best-effort final flush.
/// 5. Remaining fields (`trees`, `cache`, etc.) drop naturally after this.
impl Drop for Deployment {
    fn drop(&mut self) {
        // Step 0: stop the background capacity scanner. Joins the
        // scanner thread BEFORE other background workers — the
        // scanner only reads tree handles, but ordering is cheap
        // and keeps the shutdown sequence symmetric.
        drop(self.capacity_scanner.take());
        drop(self.space_monitor.take());

        // Step 1: stop background flush workers before touching trees.
        drop(self.flush_manager.take());

        // Step 2: stop background compaction workers.
        drop(self.compaction_scheduler.take());

        // Step 3: a clean shutdown keeps every volatile commit.
        drop(self.journal_flusher.take());
        drop(self.local_flusher.take());

        // Step 4: best-effort final flush of any remaining active memtable
        // data. A tree whose flush fails (the journal could not be synced
        // among others, or its table would take the room that open needs)
        // keeps its data in the journal for the next open.
        // A tree persists its deferred flushes once more as it goes: the
        // scope lasts until the last field drops, so a barrier refused here
        // is not written there.
        self.closing = self.leaving_room_to_open();
        for (_, tree) in self.coordinator.trees() {
            let flushed = self
                .flush_memtables_in_order(&tree)
                .and_then(|()| self.sync_tree_devices(&tree));
            if let Err(e) = flushed {
                tracing::debug!(error = %e, "final memtable flush skipped");
            }
        }
    }
}

/// What a checkpoint is written for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CheckpointUse {
    /// A copy its taker keeps: this store starts no repair from it.
    Copy,
    /// The base a later repair of this store starts from.
    RebuildBase,
}

/// Outcome of [`Deployment::create_checkpoint`].
#[derive(Debug, Default, Clone)]
pub struct CheckpointSummary {
    /// Number of partition trees checkpointed.
    pub partitions: usize,
    /// Sum of `CheckpointInfo.total_bytes` across partition trees: near
    /// zero for an all-hard-link checkpoint, large when cross-fs copy
    /// fall-back fired.
    pub total_bytes: u64,
    /// Bytes copied for the oplog directory: the active segments. Sealed
    /// segments are hard-linked and count only when linking fell back to a
    /// copy across volumes.
    pub oplog_bytes: u64,
    /// Highest captured lsm seqno across partitions — the checkpoint's
    /// logical position, used by PITR to bound oplog replay.
    pub max_seqno: lsm_tree::SeqNo,
}

/// Capture the journal directory `src` into `dst`, which must not exist,
/// returning the bytes copied. A sealed segment is never written again, so
/// it is hard-linked (copied only where the link fails, across volumes);
/// anything else, the active segment above all, is copied. Nothing is ever
/// written into an existing file: a name already taken in `dst` may be a
/// hard link to a live segment, and a copy onto it would truncate the
/// journal itself. A file that disappears between the listing and its
/// capture is skipped: the journal purge removed it, and it held only
/// entries already in the trees. A link is the segment's bytes under a
/// second name, charged once; a copy is charged to `footprints` before it is
/// written.
fn capture_journal(
    src: &Path,
    dst: &Path,
    footprints: &crate::engine::footprint::Footprints,
) -> StorageResult<u64> {
    create_dir_new(dst)?;
    let mut bytes = 0u64;
    let entries =
        std::fs::read_dir(src).map_err(|e| StorageError::Io(format!("read dir {src:?}: {e}")))?;
    for entry in entries {
        let entry = entry.map_err(|e| StorageError::Io(format!("dir entry in {src:?}: {e}")))?;
        let file_type = entry
            .file_type()
            .map_err(|e| StorageError::Io(format!("file type {:?}: {e}", entry.path())))?;
        let to = dst.join(entry.file_name());
        if file_type.is_dir() {
            bytes += capture_journal(&entry.path(), &to, footprints)?;
        } else {
            let from = entry.path();
            match crate::oplog::segment::is_sealed(&from) {
                Ok(true) => match std::fs::hard_link(&from, &to) {
                    Ok(()) => {
                        footprints
                            .linked(&from, &to)
                            .map_err(|e| StorageError::Io(format!("link {to:?}: {e}")))?;
                        continue;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                        return Err(StorageError::TargetExists {
                            path: to.display().to_string(),
                        });
                    }
                    // Across volumes, or a file system without links.
                    Err(_) => {}
                },
                Ok(false) => {}
                Err(_) if !from.exists() => continue,
                Err(e) => return Err(e),
            }
            match copy_new(&from, &to, footprints) {
                Ok(copied) => bytes += copied,
                Err(StorageError::Io(_)) if !from.exists() => {}
                Err(e) => return Err(e),
            }
        }
    }
    Ok(bytes)
}

/// Where a journal ended: the length of each of its files, by path under
/// the journal's directory. A file not listed did not exist yet.
#[derive(Debug, Default)]
pub(crate) struct JournalEnd(std::collections::HashMap<PathBuf, u64>);

/// The length of every file under the journal directory `src` now. Read
/// under the journal's append lock ([`StorageEngine::journal_end`]), each
/// ends at a whole entry.
///
/// # Errors
///
/// A directory or a file's length cannot be read.
pub(crate) fn journal_lengths(src: &Path) -> StorageResult<JournalEnd> {
    let mut end = JournalEnd::default();
    let mut pending = vec![PathBuf::new()];
    while let Some(rel) = pending.pop() {
        let dir = src.join(&rel);
        let entries = std::fs::read_dir(&dir)
            .map_err(|e| StorageError::Io(format!("read dir {dir:?}: {e}")))?;
        for entry in entries {
            let entry =
                entry.map_err(|e| StorageError::Io(format!("dir entry in {dir:?}: {e}")))?;
            let meta = entry
                .metadata()
                .map_err(|e| StorageError::Io(format!("measure {:?}: {e}", entry.path())))?;
            let name = rel.join(entry.file_name());
            if meta.is_dir() {
                pending.push(name);
            } else {
                end.0.insert(name, meta.len());
            }
        }
    }
    Ok(end)
}

/// Bring the journal copy in `dst`, taken by [`capture_journal`], up to
/// where the journal in `src` ended at `end`, never past it: a segment the
/// copy lacks is linked or copied as it was then, a segment that grew since
/// its copy is captured again up to its length then, and a segment made
/// after `end` is left out. A segment the copy holds whole is left as it
/// is, and one the purge removed since stays in the copy. Returns the bytes
/// copied.
fn capture_journal_tail(
    src: &Path,
    dst: &Path,
    end: &JournalEnd,
    footprints: &crate::engine::footprint::Footprints,
) -> StorageResult<u64> {
    let mut bytes = 0u64;
    for (name, &ended) in &end.0 {
        let from = src.join(name);
        let to = dst.join(name);
        if let Some(parent) = to.parent()
            && !parent.exists()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| StorageError::Io(format!("create dir {parent:?}: {e}")))?;
        }
        let len = |path: &Path| std::fs::metadata(path).map(|m| m.len());
        match len(&to) {
            // A segment never shrinks: a copy as long as the end is the copy.
            Ok(copied) if copied == ended => continue,
            Ok(_) => {
                // The copy is a stale copy of the active segment, never a
                // link: a linked segment is sealed and keeps its length.
                std::fs::remove_file(&to)
                    .map_err(|e| StorageError::Io(format!("replace {to:?}: {e}")))?;
                footprints.removed(&to);
            }
            Err(_) => {}
        }
        if len(&from).is_ok_and(|now| now == ended)
            && crate::oplog::segment::is_sealed(&from).unwrap_or(false)
            && std::fs::hard_link(&from, &to).is_ok()
        {
            footprints
                .linked(&from, &to)
                .map_err(|e| StorageError::Io(format!("link {to:?}: {e}")))?;
            continue;
        }
        // The journal's segments are kept for the whole checkpoint: one
        // shorter than its end, or gone, would leave the copy without
        // entries the trees rely on.
        let copied = copy_prefix(&from, &to, Some(ended), footprints)?;
        if copied != ended {
            return Err(StorageError::Io(format!(
                "copy {from:?}: {copied} bytes of the {ended} the journal ended at"
            )));
        }
        bytes += copied;
    }
    Ok(bytes)
}

/// Copy `from` into a new file `to`, refusing an existing one, unlike
/// `std::fs::copy`, which truncates whatever `to` names (the source itself,
/// when `to` is a hard link to it). The copy is charged to `footprints`
/// before it is made.
fn copy_new(
    from: &Path,
    to: &Path,
    footprints: &crate::engine::footprint::Footprints,
) -> StorageResult<u64> {
    copy_prefix(from, to, None, footprints)
}

/// [`copy_new`] of the first `limit` bytes of `from` at most, all of it
/// without one.
fn copy_prefix(
    from: &Path,
    to: &Path,
    limit: Option<u64>,
    footprints: &crate::engine::footprint::Footprints,
) -> StorageResult<u64> {
    // The source first: one the purge removed leaves no empty copy behind.
    let mut source =
        std::fs::File::open(from).map_err(|e| StorageError::Io(format!("open {from:?}: {e}")))?;
    if let Some(charge) = footprints.file(to) {
        let now = source
            .metadata()
            .map_err(|e| StorageError::Io(format!("measure {from:?}: {e}")))?
            .len();
        let len = limit.map_or(now, |limit| limit.min(now));
        // An active segment may grow while it is copied; the copy is held to
        // what was charged for it.
        charge.charge_to(len)?;
        let mut target = std::fs::File::create_new(to).map_err(|e| {
            footprints.removed(to);
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                StorageError::TargetExists {
                    path: to.display().to_string(),
                }
            } else {
                StorageError::Io(format!("create {to:?}: {e}"))
            }
        })?;
        return std::io::copy(&mut std::io::Read::take(&mut source, len), &mut target)
            .map_err(|e| StorageError::Io(format!("copy {from:?} to {to:?}: {e}")));
    }
    let mut target = std::fs::File::create_new(to).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            StorageError::TargetExists {
                path: to.display().to_string(),
            }
        } else {
            StorageError::Io(format!("create {to:?}: {e}"))
        }
    })?;
    let copied = match limit {
        Some(limit) => std::io::copy(&mut std::io::Read::take(&mut source, limit), &mut target),
        None => std::io::copy(&mut source, &mut target),
    };
    copied.map_err(|e| StorageError::Io(format!("copy {from:?} to {to:?}: {e}")))
}

/// Create directory `dir`, whose parent exists, refusing one that already
/// exists: the creation itself decides, so of two concurrent callers
/// exactly one gets it.
fn create_dir_new(dir: &Path) -> StorageResult<()> {
    std::fs::create_dir(dir).map_err(|e| {
        if e.kind() == std::io::ErrorKind::AlreadyExists {
            StorageError::TargetExists {
                path: dir.display().to_string(),
            }
        } else {
            StorageError::Io(format!("create dir {dir:?}: {e}"))
        }
    })
}

/// Create the directory a checkpoint is written into, refusing one that
/// already exists, a concurrent checkpoint's included.
pub(crate) fn claim_checkpoint_dir(target: &Path) -> StorageResult<()> {
    if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| StorageError::Io(format!("create checkpoint parent {parent:?}: {e}")))?;
    }
    create_dir_new(target)
}

/// The maintenance budget an engine opens with: `bytes_per_sec` (`0`:
/// unthrottled), backing off while reads take longer than `backoff_ms`
/// (`0`: never).
fn new_maintenance_budget(
    bytes_per_sec: u64,
    backoff_ms: u64,
) -> Arc<lsm_tree::rate_limiter::RateLimiter> {
    let budget = Arc::new(lsm_tree::rate_limiter::RateLimiter::new(bytes_per_sec));
    if backoff_ms > 0 {
        budget.set_latency_backoff(Some(lsm_tree::rate_limiter::LatencyBackoff::new(
            std::time::Duration::from_millis(backoff_ms),
        )));
    }
    budget
}

/// Directory under the data dir holding one empty file per partition whose
/// rebuild is in progress, named after the partition.
const REBUILD_INTENT_DIR: &str = "rebuild";

/// The ledger a rebuild replays closure records against: the one its source
/// cut installed, advanced entry by entry; see
/// [`Deployment::replay_closure_record`].
pub struct ClosureReplay(crate::engine::closure_ledger::ClosureLedger);

/// The writes to the deployment's records `plan` makes against `ledger`, with the timestamp to
/// write them at, or `None` when it changes nothing: the head as the plan
/// leaves it, a record per breakpoint it adds and the removal of each it
/// retires, all in the reserved namespace. The timestamp is the larger of the
/// commit ceiling and the bound less one: no earlier than the entry's own
/// writes, and below every commit the bound leaves open.
fn closure_writes(
    ledger: &crate::engine::closure_ledger::ClosureLedger,
    plan: &crate::engine::closure_ledger::ClosurePlan,
    below: u64,
) -> Option<(Vec<coordinode_core::txn::proposal::Mutation>, u64)> {
    use crate::engine::closure_ledger::HEAD_KEY;
    use coordinode_core::txn::proposal::{Mutation, PartitionId};
    let head = ledger.encode_after(plan);
    if head == ledger.encode() && plan.writes_no_breakpoint() {
        return None;
    }
    let mut mutations = Vec::with_capacity(1 + plan.added().len() + plan.retired().len());
    mutations.push(Mutation::Put {
        partition: PartitionId::Deployment,
        key: HEAD_KEY.to_vec(),
        value: head,
    });
    mutations.extend(plan.added().iter().map(|b| Mutation::Put {
        partition: PartitionId::Deployment,
        key: b.key(),
        value: b.value().to_vec(),
    }));
    mutations.extend(plan.retired().iter().map(|b| Mutation::Delete {
        partition: PartitionId::Deployment,
        key: b.key(),
    }));
    let ceiling = plan
        .added()
        .last()
        .map_or(ledger.applied_ceiling(), |b| b.ceiling);
    let bound = below.max(ledger.below());
    let at = bound.checked_sub(1).map_or(ceiling, |b| b.max(ceiling));
    Some((mutations, at))
}

/// The closure ledger's held count while the store keeps no ledger: a store
/// that applies no consensus log owes it nothing.
const NO_CLOSURE_LEDGER: u64 = u64::MAX;

/// The closure ledger and what is staged for it.
#[derive(Default)]
struct ClosureState {
    /// What readers are answered from: only what the store holds.
    ledger: crate::engine::closure_ledger::ClosureLedger,
    /// Commits applied since the last entry's plan, `(index, commit_ts)`.
    pending: Vec<(u64, u64)>,
    /// The plan of the entry whose records are being written.
    prepared: Option<crate::engine::closure_ledger::ClosurePlan>,
    /// Which installation of the ledger this is: raised when a rebuild of the
    /// deployment's records clears the tree and when a ledger is loaded into
    /// memory, so a stored record read for one installation is not answered
    /// by another.
    installation: u64,
}

/// The breakpoint records in the deployment tree's reserved key space, read
/// by bounded seeks of the tree itself: the application's scans never reach
/// that key space.
struct StoredBreakpoints<'a>(&'a Deployment);

impl crate::engine::closure_ledger::Breakpoints for StoredBreakpoints<'_> {
    fn predecessor(
        &self,
        from: u64,
        through: u64,
    ) -> StorageResult<Option<crate::engine::closure_ledger::Breakpoint>> {
        use crate::engine::closure_ledger::{Breakpoint, breakpoint_key};
        use lsm_tree::{AbstractTree, Guard as _};
        if from > through {
            return Ok(None);
        }
        #[cfg(any(test, feature = "test-faults"))]
        breakpoint_read_gate::pass();
        self.0
            .system_tree(Partition::Deployment)?
            .range(
                breakpoint_key(from)..=breakpoint_key(through),
                lsm_tree::SeqNo::MAX,
                None,
            )
            .next_back()
            .map(|guard| {
                let (key, value) = guard.into_inner()?;
                Breakpoint::decode(&key, &value)
            })
            .transpose()
    }

    fn following(
        &self,
        after: u64,
        limit: usize,
    ) -> StorageResult<Vec<crate::engine::closure_ledger::Breakpoint>> {
        use crate::engine::closure_ledger::{Breakpoint, breakpoint_key};
        use lsm_tree::{AbstractTree, Guard as _};
        let Some(from) = after.checked_add(1) else {
            return Ok(Vec::new());
        };
        self.0
            .system_tree(Partition::Deployment)?
            .range(
                breakpoint_key(from)..=breakpoint_key(u64::MAX),
                lsm_tree::SeqNo::MAX,
                None,
            )
            .take(limit)
            .map(|guard| {
                let (key, value) = guard.into_inner()?;
                Breakpoint::decode(&key, &value)
            })
            .collect()
    }
}

/// A journalled op applied without deriving its entry first: the entry's
/// DERIVED work would otherwise be skipped silently.
fn unresolved_unit() -> StorageError {
    StorageError::InvalidConfig("a journal entry replayed without its unit resolved".into())
}

/// Remove `dir` and everything under it through `fs`, the store's, which
/// takes what is gone off the endpoint's footprint; nothing to remove is
/// fine.
fn remove_dir_with(fs: &dyn lsm_tree::fs::Fs, dir: &Path) -> StorageResult<()> {
    match fs.remove_dir_all(dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == lsm_tree::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(StorageError::Io(format!("remove {dir:?}: {e}"))),
    }
}

/// Holds every read of a stored closure breakpoint until released, as a disk
/// that stopped answering would, for the process the test runs in.
#[cfg(any(test, feature = "test-faults"))]
pub mod breakpoint_read_gate {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static HELD: parking_lot::Mutex<bool> = parking_lot::Mutex::new(false);
    static RELEASED: parking_lot::Condvar = parking_lot::Condvar::new();
    static WAITING: AtomicUsize = AtomicUsize::new(0);

    /// Hold the reads from now on.
    pub fn hold() {
        *HELD.lock() = true;
    }

    /// Let every held read and every later one through.
    pub fn release() {
        *HELD.lock() = false;
        RELEASED.notify_all();
    }

    /// How many reads are held now.
    pub fn waiting() -> usize {
        WAITING.load(Ordering::Acquire)
    }

    pub(super) fn pass() {
        let mut held = HELD.lock();
        if !*held {
            return;
        }
        WAITING.fetch_add(1, Ordering::AcqRel);
        while *held {
            RELEASED.wait(&mut held);
        }
        WAITING.fetch_sub(1, Ordering::AcqRel);
    }
}

pub use crate::engine::closure_ledger::StoredCeiling;

/// A log position's commit ceiling, as [`Deployment::commit_ceiling_at`]
/// answers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitCeiling {
    /// Answered from memory.
    Known(u64),
    /// To read from the stored records ([`Deployment::read_stored_ceiling`]).
    Stored(StoredCeiling),
}

/// The file that marks a store whose log is a consensus log, in the root of
/// the endpoint that holds the log. It holds the store incarnation in hex.
const CONSENSUS_LOG_MARKER: &str = "consensus-log";

/// What the consensus log marker of a store says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsensusBinding {
    /// No marker: the store's log was never bound to a group.
    Unbound,
    /// A marker written before markers carried an incarnation.
    Unnamed,
    /// Bound, by the store incarnation the marker names.
    Bound(crate::engine::promise::Incarnation),
}

/// Which group's log, if any, the marker at `endpoint` binds the store to.
///
/// # Errors
///
/// The marker cannot be read or does not name an incarnation as one is
/// written.
fn binding_at(fs: &dyn lsm_tree::fs::Fs, endpoint: &Path) -> StorageResult<ConsensusBinding> {
    let marker = endpoint.join(CONSENSUS_LOG_MARKER);
    let Some(bytes) = crate::engine::promise::read_file(fs, &marker)? else {
        return Ok(ConsensusBinding::Unbound);
    };
    Ok(
        match crate::engine::promise::parse_incarnation(&String::from_utf8_lossy(&bytes))? {
            Some(incarnation) => ConsensusBinding::Bound(incarnation),
            None => ConsensusBinding::Unnamed,
        },
    )
}

/// Whether `config`'s store is a group member's: its marker names the
/// incarnation the second copy of the member's records is kept under.
///
/// # Errors
///
/// As [`binding_at`].
fn bound_to_a_group(config: &StorageConfig) -> StorageResult<bool> {
    let Ok(endpoint) = config.select_oplog_endpoint(0) else {
        return Ok(false);
    };
    let endpoint = &endpoint.path;
    let binding = match &config.fs {
        Some(fs) => binding_at(&**fs, endpoint)?,
        None => binding_at(&lsm_tree::fs::StdFs, endpoint)?,
    };
    Ok(matches!(binding, ConsensusBinding::Bound(_)))
}

/// What shows that the store at `endpoint`, with `trees`, keeps a replicated
/// group's history, or `None` when nothing does. The consensus log is bound
/// to the store before its first entry is written, and every entry a member
/// applies leaves Raft coverage in the trees it reaches.
fn group_history_evidence(
    endpoint: &Path,
    trees: &HashMap<Partition, lsm_tree::AnyTree>,
) -> StorageResult<Option<&'static str>> {
    if endpoint.join(CONSENSUS_LOG_MARKER).exists() {
        return Ok(Some("its log is bound to a consensus group"));
    }
    for (part, tree) in trees {
        let raft = match TreeCoverage::read(tree, Domain::Raft) {
            Ok(raft) => raft,
            // A damaged tree is rebuilt from this store's own checkpoint and
            // journal, which the other trees and the log marker vouch for.
            Err(e) if e.is_data_damage() => {
                tracing::warn!(
                    partition = part.name(),
                    error = %e,
                    "a partition's group coverage record is damaged"
                );
                continue;
            }
            Err(e) => return Err(e),
        };
        if raft.has_record() || raft.marked_indices().next().is_some() {
            return Ok(Some("its trees hold entries of a group's log"));
        }
    }
    Ok(None)
}

/// Reserve, on the footprint of a capped endpoint holding it, the room each
/// cache layer's file may reach: its `max_bytes`, twice over, since the
/// layer compacts into a fresh file beside the old one. The cache writes its
/// files directly, so the reservation is its whole charge. On a refusal
/// nothing stays reserved.
///
/// # Errors
///
/// [`StorageError::CapacityExhausted`] for a layer that does not fit;
/// [`StorageError::InvalidConfig`] for a size past what a file can hold.
fn reserve_cache_layers(
    cache: &crate::cache::config::TieredCacheConfig,
    footprints: &crate::engine::footprint::Footprints,
) -> StorageResult<()> {
    for layer in &cache.layers {
        let Some(charge) = footprints.file(&layer.path) else {
            continue;
        };
        let reserved = layer
            .max_bytes
            .checked_mul(2)
            .ok_or_else(|| {
                StorageError::InvalidConfig(format!(
                    "cache layer {:?}: max_bytes {} past what a file can hold",
                    layer.path, layer.max_bytes
                ))
            })
            .and_then(|bytes| charge.charge_to(bytes));
        if let Err(e) = reserved {
            release_cache_layers(cache, footprints);
            return Err(e);
        }
    }
    Ok(())
}

/// Bring each cache layer's charge back to what its file holds.
fn release_cache_layers(
    cache: &crate::cache::config::TieredCacheConfig,
    footprints: &crate::engine::footprint::Footprints,
) {
    for layer in &cache.layers {
        if let Some(charge) = footprints.file(&layer.path) {
            charge.settle(crate::engine::footprint::allocated_at(&layer.path).unwrap_or(0));
        }
    }
}

/// What a checkpoint's trees say of the store, read where they were pinned.
pub(crate) struct CapturedState {
    /// Where the journal ended; `None` without one.
    pub(crate) journal_end: Option<JournalEnd>,
    /// The deployment the store was bound to. Read later, it could be one
    /// founded since, which the trees do not record.
    pub(crate) deployment: Option<coordinode_core::group::DeploymentId>,
}

/// The file of a checkpoint holding the journal index a rebuild from it
/// replays from, as a sealed record ([`seal_record`]).
const REPLAY_FLOOR_FILE: &str = "replay-floor";

/// The kind of a checkpoint's replay floor record.
const REPLAY_FLOOR_MAGIC: &[u8; 8] = b"CNFLOOR1";

/// The replay floor the checkpoint in `checkpoint_dir` was sealed with, by a
/// store bound to `deployment`. Refused where the seal names another
/// deployment or none: positions in two stores' journals can be the same, and
/// two stores without a name do not differ in it.
///
/// # Errors
///
/// The checkpoint holds no such record, or it cannot be read.
fn sealed_replay_floor(
    checkpoint_dir: &Path,
    deployment: Option<coordinode_core::group::DeploymentId>,
) -> StorageResult<Result<u64, crate::engine::rebuild::RebuildRefusal>> {
    use crate::engine::rebuild::RebuildRefusal;

    let Some(seal) = read_seal(checkpoint_dir)? else {
        let path = checkpoint_dir.join(REPLAY_FLOOR_FILE);
        return Err(StorageError::Io(format!("{path:?} was never written")));
    };
    Ok(if seal.sealed_by == deployment_tag(None) {
        Err(RebuildRefusal::UnnamedCheckpoint)
    } else if seal.sealed_by != deployment_tag(deployment) {
        Err(RebuildRefusal::OtherDeployment)
    } else {
        Ok(seal.floor)
    })
}

/// What a finished checkpoint was sealed with.
struct Seal {
    /// The journal index a rebuild from it replays from; 0 when a group's log
    /// orders the store's commits.
    floor: u64,
    /// The binding of the store that wrote it, as [`deployment_tag`] forms it.
    sealed_by: [u8; 17],
}

/// The seal of the checkpoint in `checkpoint_dir`, `None` when it was never
/// finished: the seal is written last.
///
/// # Errors
///
/// The seal is there and cannot be read, or is damaged.
fn read_seal(checkpoint_dir: &Path) -> StorageResult<Option<Seal>> {
    let path = checkpoint_dir.join(REPLAY_FLOOR_FILE);
    // no-std: StoragePort trait, caller-injected
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(StorageError::Io(format!("read {path:?}: {e}"))),
    };
    open_record(REPLAY_FLOOR_MAGIC, &bytes)
        .and_then(|payload| {
            let (floor, sealed_by) = payload.split_first_chunk::<8>().ok_or("too short")?;
            Ok(Some(Seal {
                floor: u64::from_be_bytes(*floor),
                sealed_by: sealed_by.try_into().map_err(|_| "of another length")?,
            }))
        })
        .map_err(|why| StorageError::Io(format!("{path:?} is not a replay floor: {why}")))
}

/// The kind of the records a Schema rebuild keeps in its intent.
const KEPT_ROWS_MAGIC: &[u8; 8] = b"CNKEPT01";

/// A deployment binding as a record holds it: a presence byte and the id.
fn deployment_tag(deployment: Option<coordinode_core::group::DeploymentId>) -> [u8; 17] {
    let mut tag = [0u8; 17];
    if let Some(id) = deployment {
        tag[0] = 1;
        tag[1..].copy_from_slice(&id.0);
    }
    tag
}

/// `payload` as a record that reads back only whole and as the kind it was
/// written as: `magic`, the payload's length, the payload, and a CRC-32C of
/// all of it.
fn seal_record(magic: &[u8; 8], payload: &[u8]) -> StorageResult<Vec<u8>> {
    let len = u32::try_from(payload.len())
        .map_err(|_| StorageError::InvalidConfig(format!("a record of {} bytes", payload.len())))?;
    let mut bytes = Vec::with_capacity(magic.len() + 4 + payload.len() + 4);
    bytes.extend_from_slice(magic);
    bytes.extend_from_slice(&len.to_le_bytes());
    bytes.extend_from_slice(payload);
    let sum = crc32c::crc32c(&bytes);
    bytes.extend_from_slice(&sum.to_le_bytes());
    Ok(bytes)
}

/// The payload of a record [`seal_record`] wrote with `magic`, or why
/// `bytes` is not one.
fn open_record<'a>(magic: &[u8; 8], bytes: &'a [u8]) -> Result<&'a [u8], &'static str> {
    if bytes.len() < magic.len() + 8 {
        return Err("shorter than its header");
    }
    let (body, sum) = bytes.split_at(bytes.len() - 4);
    let mut stored = [0u8; 4];
    stored.copy_from_slice(sum);
    if crc32c::crc32c(body) != u32::from_le_bytes(stored) {
        return Err("checksum mismatch");
    }
    if &body[..magic.len()] != magic {
        return Err("a record of another kind");
    }
    let mut len = [0u8; 4];
    len.copy_from_slice(&body[magic.len()..magic.len() + 4]);
    let payload = &body[magic.len() + 4..];
    if usize::try_from(u32::from_le_bytes(len)).ok() != Some(payload.len()) {
        return Err("length does not match its payload");
    }
    Ok(payload)
}

/// The rebuild intent file of a `STORAGE COLUMNAR` table is its namespace's
/// directory name and its id behind this prefix, so a table never names a
/// tree's.
const TABLE_INTENT_PREFIX: &str = "table.";

/// What precedes the name of a rebuild intent while it is written, until it
/// is whole on disk and takes the name. No tree or table intent starts so.
const STAGED_INTENT_PREFIX: &str = "staged.";

/// A tree a rebuild intent names.
#[derive(Debug, Clone, Copy)]
enum RebuildTarget<'a> {
    /// A partition's tree of the system set or of a namespace's.
    Tree(TreeId),
    /// A `STORAGE COLUMNAR` table of a namespace.
    #[cfg_attr(not(feature = "columnar"), allow(dead_code))]
    Table(NamespaceId, &'a str),
}

impl RebuildTarget<'_> {
    /// The intent's file name: the tree's name with `.` between its parts
    /// (neither a partition's name nor a namespace's directory holds one), or
    /// the table's behind [`TABLE_INTENT_PREFIX`].
    fn file_name(self) -> String {
        match self {
            Self::Tree(id) => id.name().replace('/', "."),
            Self::Table(namespace, table) => {
                let table = crate::engine::scope::table_file_name(table);
                format!("{TABLE_INTENT_PREFIX}{}.{table}", namespace.dir_name())
            }
        }
    }
}

/// Record, durably, that `target` of the store at `data_dir` holds an
/// unknown part of its data and of its coverage record, and must be rebuilt.
/// An intent that stands already stays with the records it holds.
fn write_rebuild_intent(data_dir: &Path, target: RebuildTarget<'_>) -> StorageResult<()> {
    let dir = data_dir.join(REBUILD_INTENT_DIR);
    let name = target.file_name();
    let io = |what: &str, e: std::io::Error| match e.kind() {
        // Kept typed: a full disk is waited out, not failed on.
        std::io::ErrorKind::StorageFull => StorageError::Engine(e.into()),
        _ => StorageError::Io(format!("rebuild intent for {name}: {what}: {e}")),
    };
    // no-std: StoragePort trait, caller-injected
    std::fs::create_dir_all(&dir).map_err(|e| io("create dir", e))?;
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join(&name))
        .map_err(|e| io("create", e))?;
    file.sync_all().map_err(|e| io("sync", e))?;
    sync_dir(&dir)?;
    sync_dir(data_dir)
}

/// [`write_rebuild_intent`] holding `kept`: what the rebuild keeps of the
/// tree it clears, durable before the clear, so a rebuild cut short after
/// it still has them. The file is charged to `footprints` before it is
/// written.
fn write_rebuild_intent_with(
    data_dir: &Path,
    target: RebuildTarget<'_>,
    kept: Vec<u8>,
    footprints: &crate::engine::footprint::Footprints,
) -> StorageResult<()> {
    replacement::write_intents(
        &lsm_tree::fs::StdFs,
        data_dir,
        &[(target, kept)],
        footprints,
    )
}

/// The node's own records of tree `id` its pending rebuild keeps
/// ([`write_rebuild_intent_with`]): `None` when no rebuild of it is pending,
/// or its intent holds none to prove them by.
fn read_kept_rows(data_dir: &Path, id: TreeId) -> StorageResult<Option<Rows>> {
    let mut rows = read_intent_rows(data_dir, id)?;
    if let Some(rows) = &mut rows {
        rows.retain(|(key, _)| *key != coverage::REBUILD_BOUND_KEY);
    }
    Ok(rows)
}

/// Every row the rebuild intent of tree `id` holds: the records of this
/// member it keeps for the tree, and the bound the rebuild itself goes by
/// ([`coverage::REBUILD_BOUND_KEY`]). `None` as [`read_kept_rows`] says.
fn read_intent_rows(data_dir: &Path, id: TreeId) -> StorageResult<Option<Rows>> {
    let path = data_dir
        .join(REBUILD_INTENT_DIR)
        .join(RebuildTarget::Tree(id).file_name());
    // no-std: StoragePort trait, caller-injected
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(StorageError::Io(format!("read {path:?}: {e}"))),
    };
    if bytes.is_empty() {
        return Ok(None);
    }
    // Records that do not read back whole prove nothing.
    let Ok(payload) = open_record(KEPT_ROWS_MAGIC, &bytes) else {
        tracing::error!(path = %path.display(), "the records a rebuild kept are damaged");
        return Ok(None);
    };
    rmp_serde::from_slice(payload)
        .map(Some)
        .map_err(|e| StorageError::Io(format!("decode the records kept in {path:?}: {e}")))
}

/// Whether the pending rebuild of the deployment's tree `id` has cleared
/// nothing of it: its intent is written without records
/// ([`write_rebuild_intent`]), and the clear is always preceded by one that
/// has them, an empty set included ([`write_rebuild_intent_with`]).
fn keeps_no_rows(data_dir: &Path, id: TreeId) -> StorageResult<bool> {
    let path = data_dir
        .join(REBUILD_INTENT_DIR)
        .join(RebuildTarget::Tree(id).file_name());
    // no-std: StoragePort trait, caller-injected
    match std::fs::metadata(&path) {
        Ok(intent) => Ok(intent.len() == 0),
        Err(e) => Err(StorageError::Io(format!("read {path:?}: {e}"))),
    }
}

/// `kept` as a rebuild intent holds them.
fn encode_kept_rows(kept: &Rows) -> StorageResult<Vec<u8>> {
    let payload = rmp_serde::to_vec(kept)
        .map_err(|e| StorageError::Io(format!("encode the records a rebuild keeps: {e}")))?;
    seal_record(KEPT_ROWS_MAGIC, &payload)
}

/// Drop the rebuild intent of `target`, its rebuilt tree on disk, and what
/// `footprints` was charged for it.
fn remove_rebuild_intent(
    data_dir: &Path,
    target: RebuildTarget<'_>,
    footprints: &crate::engine::footprint::Footprints,
) -> StorageResult<()> {
    replacement::remove_intents(&lsm_tree::fs::StdFs, data_dir, &[target], footprints)
}

/// The trees whose rebuild started and did not finish.
#[derive(Debug, Default)]
struct RebuildIntents {
    trees: Vec<TreeId>,
    tables: Vec<(NamespaceId, String)>,
}

impl RebuildIntents {
    #[cfg(feature = "columnar")]
    fn has_table(&self, namespace: NamespaceId, id: &str) -> bool {
        self.tables
            .iter()
            .any(|(of, table)| *of == namespace && table == id)
    }
}

fn read_rebuild_intents(data_dir: &Path) -> StorageResult<RebuildIntents> {
    let dir = data_dir.join(REBUILD_INTENT_DIR);
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(RebuildIntents::default());
        }
        Err(e) => return Err(StorageError::Io(format!("read {dir:?}: {e}"))),
    };
    let mut pending = RebuildIntents::default();
    for entry in entries {
        let entry = entry.map_err(|e| StorageError::Io(format!("entry in {dir:?}: {e}")))?;
        let name = entry.file_name();
        let unknown = || StorageError::Io(format!("unknown rebuild intent {name:?} in {dir:?}"));
        let name = name.to_str().ok_or_else(unknown)?;
        // Never published: whatever its tree was owed before stands.
        if name.starts_with(STAGED_INTENT_PREFIX) {
            continue;
        }
        if let Some(rest) = name.strip_prefix(TABLE_INTENT_PREFIX) {
            let (namespace, table) = rest
                .split_once('.')
                .and_then(|(dir, table)| {
                    let table = crate::engine::scope::table_of_file_name(table)?;
                    Some((NamespaceId::from_dir_name(dir)?, table))
                })
                .ok_or_else(unknown)?;
            pending.tables.push((namespace, table));
            continue;
        }
        let id = TreeId::parse(&name.replace('.', "/")).ok_or_else(unknown)?;
        pending.trees.push(id);
    }
    Ok(pending)
}

/// Make the entries of `dir` durable.
fn sync_dir(dir: &Path) -> StorageResult<()> {
    lsm_tree::fs::Fs::sync_directory(&lsm_tree::fs::StdFs, dir)
        .map_err(|e| StorageError::Io(format!("sync {dir:?}: {e}")))
}

/// Most tree barriers a member's stop or a snapshot's install runs at once,
/// the caller's included: a namespace's own trees fit, and a deployment of
/// many namespaces starts no more threads than this. The threads all but
/// only wait on syncs, so the bound is on threads, not on cores.
const TREE_BARRIER_THREADS: usize = 16;

/// Run `barrier` on every item, at most `workers` at once: the caller runs
/// them too, and the threads it could start take the rest beside it. A
/// thread the OS refuses only leaves more to the caller; nothing is skipped.
/// Every barrier runs to its end before this returns, whatever the others
/// did; the first failure is returned. A build that unwinds returns a
/// barrier's panic as a failure too; one that aborts on a panic stops there.
fn barriers_side_by_side<T: Sync>(
    items: &[T],
    workers: usize,
    barrier: impl Fn(&T) -> StorageResult<()> + Sync,
) -> StorageResult<()> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let run = || -> StorageResult<()> {
        let mut failed = None;
        while let Some(item) = items.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| barrier(item)))
                .unwrap_or_else(|_| Err(StorageError::Io("a tree barrier panicked".into())));
            if let Err(e) = outcome {
                failed.get_or_insert(e);
            }
        }
        failed.map_or(Ok(()), Err)
    };
    // The caller is one of the workers.
    let helpers = match workers.min(items.len()) {
        0 => 0,
        n => n - 1,
    };
    if helpers == 0 {
        return run();
    }
    std::thread::scope(|scope| {
        let started: Vec<_> = (0..helpers)
            .map_while(|_| {
                std::thread::Builder::new()
                    .name("tree-barrier".to_string())
                    .spawn_scoped(scope, run)
                    .ok()
            })
            .collect();
        let mut result = run();
        for helper in started {
            let joined = helper
                .join()
                .unwrap_or_else(|_| Err(StorageError::Io("a tree barrier panicked".into())));
            if result.is_ok() {
                result = joined;
            }
        }
        result
    })
}

/// Write the `STORAGE COLUMNAR` rows one apply of a log's entry holds of a
/// table at `seqno`, with that apply's coverage marker, `mark`, in the same lsm
/// batch, so the table tree holds all of it or nothing. Returns the bytes the
/// write added and the memtable's size after it, as the flush trigger takes
/// them.
#[cfg(feature = "columnar")]
fn apply_columnar_rows<K, V>(
    tree: &lsm_tree::AnyTree,
    rows: impl IntoIterator<Item = (K, V), IntoIter: ExactSizeIterator>,
    seqno: lsm_tree::SeqNo,
    mark: Option<coverage::Mark>,
) -> StorageResult<(u64, u64)>
where
    K: Into<lsm_tree::UserKey>,
    V: Into<lsm_tree::UserValue>,
{
    let rows = rows.into_iter();
    let mut batch = lsm_tree::WriteBatch::with_capacity(rows.len() + 1);
    for (key, value) in rows {
        batch.insert(key, value);
    }
    if let Some(mark) = mark {
        batch.insert(mark.key().as_slice(), &[][..]);
    }
    Ok(tree.apply_batch(batch, seqno)?)
}

mod content_repair;
mod deployment_bootstrap;
mod journal_replay;
mod lost_records;
mod namespace_gates;
pub(crate) mod namespace_open;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod namespace_tests;
mod raft_coverage;
mod records_repair;
mod replacement;
#[cfg(feature = "columnar")]
mod table_rows;
pub(crate) use content_repair::ContentRow;
pub use content_repair::ContentWriter;
#[cfg(any(test, feature = "test-faults"))]
pub use deployment_bootstrap::CUT_AFTER_CLEAR as DEPLOYMENT_REBUILD_CUT_AFTER_CLEAR;
pub use raft_coverage::{
    PartitionCopy, RaftApplied, RaftApplyFence, RaftApplyState, RaftCoverage, RaftHeld,
    RaftPosition, UnitTree, is_node_local,
};
pub use replacement::RowsCopy;

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod checkpoint_tests;

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod oplog_journal_recovery_tests;

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod merge_tests;

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod retention_tests;

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod closure_tests;

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod deployment_bootstrap_tests;

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod cache_tests;

#[cfg(test)]
#[allow(clippy::expect_used)]
mod maintenance_tests;

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tuning_tests;

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod barrier_tests;

#[cfg(all(test, feature = "columnar"))]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod columnar_table_tests;
