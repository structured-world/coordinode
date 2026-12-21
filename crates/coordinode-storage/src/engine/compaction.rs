//! CompactionScheduler: priority-based LSM compaction worker pool.
//!
//! Monitor thread checks all partition trees when something changed what
//! compaction has to do (a flush added a table, a compaction finished) and
//! submits [`CompactionRequest`]s sorted by priority (Urgent → High → Normal
//! → Low) via a flume channel to N worker threads. Workers call
//! `tree.compact(strategy, gc_watermark)` with the tree's own strategy of the
//! configured kind. The `STORAGE COLUMNAR` tables, created and dropped at run
//! time, are compacted with the partitions, and each gets its own
//! backpressure verdict, which gates its writes. Between events nothing
//! runs: an idle engine has nothing to compact, and asking every tree again
//! on a timer only costs wakeups.
//!
//! Priority rules (per partition per poll cycle):
//!   - **Urgent**: `l0_run_count > l0_urgent_threshold` — write stall imminent
//!   - **High**: Adj partition — posting lists benefit most from compaction
//!   - **Low**: Blob partition — large values, compaction is expensive
//!   - **Normal**: all other partitions (Node, EdgeProp, Schema, Idx, BlobRef, Raft)
//!
//! Sub-compaction parallelism is achieved by having N workers compact
//! different partitions concurrently from the shared priority queue.
//!
//! Shutdown is automatic via [`Drop`] — identical lifecycle to [`super::flush::FlushManager`].

use std::collections::HashMap;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use lsm_tree::AbstractTree;

use crate::engine::coordinator::GcWatermarks;
use crate::engine::flush::{TableSource, TableTree, TreeRef};
use crate::engine::open_sets::OpenSets;
use crate::engine::partition::Partition;
use crate::engine::scope::TreeId;
use crate::error::{StorageError, StorageResult};
use coordinode_core::txn::wake::Wake;

/// Compaction priority — lower numeric value = higher urgency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum CompactionPriority {
    /// L0 run count exceeded threshold: write stall imminent.
    Urgent = 0,
    /// Adj partition: posting lists benefit most from compaction.
    High = 1,
    /// All other partitions (Node, EdgeProp, Schema, Idx, BlobRef, Raft).
    Normal = 2,
    /// Blob partition: large values make compaction expensive.
    Low = 3,
}

/// How the trees' compactions are chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionStrategyKind {
    /// Leveled compaction: each level a fixed size ratio over the one above.
    #[default]
    Leveled,
    /// Merges planned for query throughput over a compaction round, sized to
    /// the maintenance budget (Wang et al., SIGMOD 2025).
    Planned,
}

impl CompactionStrategyKind {
    /// A strategy of this kind for one tree: a planned one keeps the plan it
    /// worked out for that tree, so trees never share one.
    pub(crate) fn for_tree(self) -> Arc<dyn lsm_tree::compaction::CompactionStrategy> {
        match self {
            Self::Leveled => Arc::new(lsm_tree::compaction::Leveled::default()),
            Self::Planned => Arc::new(lsm_tree::compaction::Planned::default()),
        }
    }
}

/// Which tree a compaction request is for.
#[derive(Clone)]
enum CompactionSource {
    Partition(TreeId),
    Table,
}

impl CompactionSource {
    /// The `partition` label of its metrics: every set's tree of a partition
    /// shares one, and the columnar tables share one, so the number of sets
    /// and tables does not grow the label set.
    fn name(&self) -> &'static str {
        match self {
            Self::Partition(tree) => tree.part.name(),
            Self::Table => "tables",
        }
    }
}

impl std::fmt::Display for CompactionSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Partition(tree) => write!(f, "{tree}"),
            Self::Table => f.write_str("tables"),
        }
    }
}

/// Request to compact a single tree.
struct CompactionRequest {
    tree: TreeRef,
    source: CompactionSource,
    strategy: Arc<dyn lsm_tree::compaction::CompactionStrategy>,
    priority: CompactionPriority,
    gc_watermark: u64,
    /// The tree's "a request is queued" flag, cleared by the worker that
    /// takes this request.
    queued: Arc<AtomicBool>,
}

/// Background priority-based LSM compaction worker pool.
///
/// Started by [`crate::engine::core::StorageEngine::finish_open`] and dropped
/// automatically when the engine drops. Declared as the second field in
/// `StorageEngine` (after `flush_manager`, before `trees`) to ensure worker
/// threads are joined before tree handles are released.
pub(crate) struct CompactionScheduler {
    workers: Vec<std::thread::JoinHandle<()>>,
    monitor: Option<std::thread::JoinHandle<()>>,
    shutdown: Arc<AtomicBool>,
    /// The monitor's wakeup, notified on shutdown so the monitor sees the flag.
    wake: Arc<Wake>,
    /// Sender clone held here so it can be dropped explicitly before joining workers.
    sender: Option<flume::Sender<CompactionRequest>>,
}

impl CompactionScheduler {
    /// Start the compaction scheduler.
    ///
    /// Spawns one monitor thread, woken through `wake` (which the flush
    /// workers notify after each flush), and `num_workers` worker threads.
    /// Every tree compacts under a strategy of kind `strategy`; `tables` lists
    /// the trees created and dropped at run time, compacted with the
    /// partition trees.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any background thread fails to spawn (OS resource limit).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start(
        trees: Arc<OpenSets>,
        gc_watermarks: GcWatermarks,
        num_workers: usize,
        l0_urgent_threshold: usize,
        debt_urgent_bytes: u64,
        write_pressure: Arc<std::sync::atomic::AtomicU8>,
        wake: Arc<Wake>,
        strategy: CompactionStrategyKind,
        tables: Option<TableSource>,
        copies: CopyUpkeep,
    ) -> StorageResult<Self> {
        let shutdown = Arc::new(AtomicBool::new(false));
        let (sender, receiver) = request_queue();

        // Spawn N worker threads.
        let mut workers = Vec::with_capacity(num_workers);
        for i in 0..num_workers {
            let rx = receiver.clone();
            let compacted = Arc::clone(&wake);
            let stopping = Arc::clone(&shutdown);
            let handle = std::thread::Builder::new()
                .name(format!("coord-compact-worker-{i}"))
                .spawn(move || compaction_worker_loop(rx, &compacted, &stopping))
                .map_err(|e| {
                    StorageError::InvalidConfig(format!("compaction worker spawn: {e}"))
                })?;
            workers.push(handle);
        }

        let tx = sender.clone();
        let shutdown_m = Arc::clone(&shutdown);
        let wake_m = Arc::clone(&wake);
        let monitor = std::thread::Builder::new()
            .name("coord-compact-monitor".to_string())
            .spawn(move || {
                compaction_monitor_loop(
                    &trees,
                    MonitorConfig {
                        sender: tx,
                        gc_watermarks,
                        l0_urgent_threshold,
                        debt_urgent_bytes,
                        write_pressure,
                        shutdown: shutdown_m,
                        strategy,
                        tables,
                        copies,
                    },
                    &wake_m,
                );
            })
            .map_err(|e| StorageError::InvalidConfig(format!("compaction monitor spawn: {e}")))?;

        Ok(Self {
            workers,
            monitor: Some(monitor),
            shutdown,
            wake,
            sender: Some(sender),
        })
    }

    /// Start no compaction from now on, without waiting: the monitor ends
    /// its passes and the workers take no queued request into work, while
    /// the compactions they already took finish. For an engine about to
    /// close, whose stop would otherwise share the disk with compactions it
    /// does not need: nothing judges backpressure any more, so the engine
    /// must take no new commands after this. The scheduler's drop sets the
    /// same flag, so a closing engine drops its queue the same way.
    pub(crate) fn stop_starting(&self) {
        self.shutdown.store(true, Ordering::Release);
        self.wake.notify();
    }
}

/// The queue the monitor hands requests to the workers through.
///
/// Unbounded, so no request is ever dropped: a dropped one was asked for again
/// only when another compaction finished, and after the last one nothing did.
/// It still stays short, because a tree is queued at most once at a time.
fn request_queue() -> (
    flume::Sender<CompactionRequest>,
    flume::Receiver<CompactionRequest>,
) {
    flume::unbounded()
}

impl Drop for CompactionScheduler {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        self.wake.notify();
        if let Some(monitor) = self.monitor.take() {
            let _ = monitor.join();
        }
        drop(self.sender.take());
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// Assign a [`CompactionPriority`] to a partition based on its current L0
/// state and pending-compaction byte debt.
///
/// Either urgency axis alone is sufficient: a tall L0 spikes read
/// amplification even with little total debt, and a large byte debt starves
/// the size targets even when L0 itself is short (heavy overwrite workloads
/// accumulate debt in the mid levels).
///
/// Exposed for unit testing. Used by the monitor thread each poll cycle.
pub(crate) fn compaction_priority(
    partition: Partition,
    l0_run_count: usize,
    urgent_threshold: usize,
    debt_bytes: u64,
    debt_urgent_bytes: u64,
) -> CompactionPriority {
    if l0_run_count > urgent_threshold || (debt_urgent_bytes > 0 && debt_bytes >= debt_urgent_bytes)
    {
        return CompactionPriority::Urgent;
    }
    match partition {
        Partition::Adj => CompactionPriority::High,
        Partition::Blob => CompactionPriority::Low,
        _ => CompactionPriority::Normal,
    }
}

/// A tree the monitor watches, with the strategy it compacts under.
struct MonitoredTree {
    /// Weak for a table, which the monitor must not hold open between
    /// passes, while it sleeps.
    tree: TreeRef,
    source: CompactionSource,
    strategy: Arc<dyn lsm_tree::compaction::CompactionStrategy>,
    /// A table's id and where its own verdict is latched; `None` for a
    /// partition, whose verdict joins the partitions' one.
    table: Option<MonitoredTable>,
    /// Set while a request for this tree waits in the queue, so a pass does
    /// not queue it again.
    queued: Arc<AtomicBool>,
}

/// What the monitor keeps of a table beside its tree.
struct MonitoredTable {
    /// The namespace the table is named in.
    namespace: crate::engine::scope::NamespaceId,
    id: String,
    pressure: Arc<std::sync::atomic::AtomicU8>,
    metrics: Arc<crate::engine::owned_metrics::TableMetrics>,
}

/// What the monitor runs with, bundled to keep its signature short.
struct MonitorConfig {
    sender: flume::Sender<CompactionRequest>,
    gc_watermarks: GcWatermarks,
    l0_urgent_threshold: usize,
    debt_urgent_bytes: u64,
    write_pressure: Arc<std::sync::atomic::AtomicU8>,
    shutdown: Arc<AtomicBool>,
    strategy: CompactionStrategyKind,
    tables: Option<TableSource>,
    copies: CopyUpkeep,
}

/// The monitor's step of counting the derived copies the namespaces asked
/// to have counted: one bounded portion per call, answering whether more is
/// left.
pub(crate) type CopyUpkeep = Box<dyn Fn() -> bool + Send>;

/// Monitor loop: polls all trees, assigns priorities, submits requests, and
/// latches the backpressure verdicts (0/1/2 = none/slowdown/stop): the worst
/// partition's into `write_pressure` for the commit-path check, each table's
/// into its own, which that table's writes check.
fn compaction_monitor_loop(sets: &OpenSets, cfg: MonitorConfig, wake: &Wake) {
    wake.bind();
    // A tree's strategy lives as long as its set or table: one dropped since
    // the last pass loses it, one opened gets its own at the pass that finds
    // it.
    let mut trees: HashMap<TreeId, MonitoredTree> = HashMap::new();
    // By the table tree's own id: a table of the same name in another
    // namespace, or one created again under its name, is watched apart.
    let mut tables: HashMap<lsm_tree::TreeId, MonitoredTree> = HashMap::new();
    while !cfg.shutdown.load(Ordering::Relaxed) {
        refresh_partition_trees(sets, &cfg, &mut trees);
        if let Some(source) = &cfg.tables {
            refresh_tables(source, &cfg, &mut tables);
        }
        // Build requests sorted by priority: Urgent (0) first, Low (3) last.
        // Along the way, judge every tree's backpressure.
        let mut pressure = PressureTally::default();
        let mut requests: Vec<CompactionRequest> = trees
            .values()
            .chain(tables.values())
            .filter_map(|monitored| pressure.judge(monitored, &cfg))
            .collect();
        pressure.publish(&cfg);

        requests.sort_by_key(|r| r.priority);

        for req in requests {
            // Fails only once the workers are gone, at shutdown.
            let _ = cfg.sender.send(req);
        }

        // A count of stored copies asked for goes on portion after portion
        // here, with no pass over the trees between portions, until it is
        // done or a compaction event or the stop is waiting: the pass that
        // event needs comes first, the count resuming after it.
        while (cfg.copies)() && !wake.is_pending() && !cfg.shutdown.load(Ordering::Relaxed) {}
        wake.wait(None);
    }
}

/// Keep one monitored tree per partition tree of the open sets: one dropped
/// since the last pass loses its strategy, one opened gets its own.
fn refresh_partition_trees(
    sets: &OpenSets,
    cfg: &MonitorConfig,
    trees: &mut HashMap<TreeId, MonitoredTree>,
) {
    let listed = sets.list();
    trees.retain(|id, _| listed.iter().any(|(listed, _)| listed == id));
    for (id, tree) in listed {
        trees.entry(id).or_insert_with(|| MonitoredTree {
            tree: TreeRef::Partition(tree.downgrade()),
            source: CompactionSource::Partition(id),
            strategy: cfg.strategy.for_tree(),
            table: None,
            queued: Arc::default(),
        });
    }
}

/// Keep one monitored tree per live table `source` lists, by its tree: a
/// table dropped since the last pass loses its own, and every tree listed
/// for the first time, a table of the same name in another namespace or one
/// created again under its name, gets a strategy and a verdict of its own.
fn refresh_tables(
    source: &TableSource,
    cfg: &MonitorConfig,
    tables: &mut HashMap<lsm_tree::TreeId, MonitoredTree>,
) {
    let listed = source();
    tables.retain(|tree, _| listed.iter().any(|t| t.tree_id == *tree));
    for TableTree {
        namespace,
        id,
        tree_id,
        tree,
        pressure,
        metrics,
    } in listed
    {
        tables.entry(tree_id).or_insert_with(|| MonitoredTree {
            tree: TreeRef::Table(tree),
            source: CompactionSource::Table,
            strategy: cfg.strategy.for_tree(),
            table: Some(MonitoredTable {
                namespace,
                id,
                pressure,
                metrics,
            }),
            queued: Arc::default(),
        });
    }
}

/// The backpressure one monitor pass finds: the partitions' worst gates the
/// commit path, a table's gates that table's writes. The tables share one
/// partition label, their worst tier and total debt, beside each live
/// table's own series.
#[derive(Default)]
struct PressureTally {
    worst_tier: u8,
    tables_tier: u8,
    tables_debt: u64,
    /// Per partition label, across every set holding one: the worst tier and
    /// the total debt, so the label set does not grow with the sets.
    by_label: HashMap<&'static str, (u8, u64)>,
}

impl PressureTally {
    /// Judge `monitored`'s backpressure and compaction need, and the request
    /// to queue for it: none for a tree gone or one whose request waits.
    fn judge(
        &mut self,
        monitored: &MonitoredTree,
        cfg: &MonitorConfig,
    ) -> Option<CompactionRequest> {
        let MonitoredTree {
            tree: handle,
            source,
            strategy,
            table,
            queued,
        } = monitored;
        // A table being dropped is judged no more. Its series is set while
        // the tree is held, and its drop removes the series once the tree has
        // closed, so none outlives the table.
        let (l0, debt, tier) = handle.with_live(|tree| {
            let l0 = tree.l0_run_count();
            let debt = tree.compaction_debt(strategy.as_ref());
            let tier = match tree.write_backpressure(strategy.as_ref()) {
                lsm_tree::Backpressure::None => 0u8,
                lsm_tree::Backpressure::Slowdown { .. } => 1,
                lsm_tree::Backpressure::Stop => 2,
            };
            if let Some(MonitoredTable {
                namespace,
                id,
                metrics,
                ..
            }) = table
            {
                metrics.set(*namespace, id, tier, debt);
            }
            (l0, debt, tier)
        })?;
        // The tables are node rows kept apart: they keep the versions the
        // node partition keeps.
        let partition = match source {
            CompactionSource::Partition(tree) => tree.part,
            CompactionSource::Table => Partition::Node,
        };
        let priority = compaction_priority(
            partition,
            l0,
            cfg.l0_urgent_threshold,
            debt,
            cfg.debt_urgent_bytes,
        );
        if tier == 2 {
            // An operator seeing WRITE_BACKPRESSURE rejections needs to know
            // which tree tripped it and on which axis.
            tracing::warn!(
                tree = %source,
                namespace = table.as_ref().map(|t| t.namespace.as_raw()),
                table = table.as_ref().map(|t| t.id.as_str()),
                l0_run_count = l0,
                compaction_debt_bytes = debt,
                "write-backpressure STOP: shedding client writes until \
                 compaction catches up"
            );
        }
        self.note(source, table.as_ref(), tier, debt);
        // Its waiting request will run: one more adds nothing.
        if queued.swap(true, Ordering::AcqRel) {
            return None;
        }
        Some(CompactionRequest {
            tree: handle.clone(),
            source: source.clone(),
            strategy: Arc::clone(strategy),
            priority,
            gc_watermark: cfg.gc_watermarks.for_partition(partition),
            queued: Arc::clone(queued),
        })
    }

    /// Count one tree's tier and debt: a table's into its own verdict and the
    /// tables' label, a partition's into the commit path's and its label.
    fn note(
        &mut self,
        source: &CompactionSource,
        table: Option<&MonitoredTable>,
        tier: u8,
        debt: u64,
    ) {
        match table {
            Some(MonitoredTable { pressure, .. }) => {
                pressure.store(tier, Ordering::Relaxed);
                self.tables_tier = self.tables_tier.max(tier);
                // Bytes on the endpoints' disks: far below u64::MAX.
                self.tables_debt += debt;
            }
            None => {
                self.worst_tier = self.worst_tier.max(tier);
                let label = self.by_label.entry(source.name()).or_insert((0, 0));
                label.0 = label.0.max(tier);
                // Bytes on the endpoints' disks: far below u64::MAX.
                label.1 += debt;
            }
        }
    }

    /// Latch the commit path's verdict and publish the labels' tiers and
    /// debts.
    fn publish(self, cfg: &MonitorConfig) {
        cfg.write_pressure.store(self.worst_tier, Ordering::Relaxed);
        for (label, (tier, debt)) in self.by_label {
            record_pressure(label, tier, debt);
        }
        if cfg.tables.is_some() {
            record_pressure(
                CompactionSource::Table.name(),
                self.tables_tier,
                self.tables_debt,
            );
        }
    }
}

/// Publish one metrics label's backpressure tier and compaction debt.
fn record_pressure(label: &'static str, tier: u8, debt: u64) {
    metrics::gauge!("coordinode_storage_backpressure_tier", "partition" => label)
        .set(f64::from(tier));
    metrics::gauge!("coordinode_storage_compaction_debt_bytes", "partition" => label)
        .set(debt as f64);
}

/// Worker loop: receives compaction requests and runs each under its tree's
/// strategy.
///
/// Blocks on the channel with no timeout: the scheduler's drop closes the
/// channel, which is what ends the loop. A compaction that did work wakes the
/// monitor, because the result can make another level due. Once `stopping`
/// is set, requests still queued are taken off and not run.
fn compaction_worker_loop(
    receiver: flume::Receiver<CompactionRequest>,
    compacted: &Wake,
    stopping: &AtomicBool,
) {
    // The thread runs compactions only.
    let _maintenance = crate::engine::footprint::MaintenanceScope::enter();
    while let Ok(CompactionRequest {
        tree,
        source,
        strategy,
        priority,
        gc_watermark,
        queued,
    }) = receiver.recv()
    {
        // Cleared before the compaction, so a change it does not see queues
        // the tree again.
        queued.store(false, Ordering::Release);
        // The engine is closing: a request queued before the stop, by a pass
        // that ran on, is taken off without being started.
        if stopping.load(Ordering::Acquire) {
            continue;
        }
        let started = std::time::Instant::now();
        // A table dropped since the request was queued has nothing to compact.
        let Some(result) = tree.with_live(|tree| tree.compact(strategy, gc_watermark)) else {
            continue;
        };
        match result {
            Ok(result) if result.action != lsm_tree::compaction::CompactionAction::Nothing => {
                // A move rewrites nothing, a merge rewrites its inputs: the
                // two cost differently, so they are counted apart.
                let action = match result.action {
                    lsm_tree::compaction::CompactionAction::Merged => "merged",
                    lsm_tree::compaction::CompactionAction::Moved => "moved",
                    lsm_tree::compaction::CompactionAction::Dropped => "dropped",
                    lsm_tree::compaction::CompactionAction::Nothing => "nothing",
                };
                metrics::counter!(
                    "coordinode_storage_compaction_total",
                    "partition" => source.name(),
                    "action" => action
                )
                .increment(1);
                metrics::histogram!(
                    "coordinode_storage_compaction_duration_seconds",
                    "partition" => source.name()
                )
                .record(started.elapsed().as_secs_f64());
                tracing::debug!(
                    partition = source.name(),
                    action,
                    ?priority,
                    tables_in = result.tables_in,
                    tables_out = result.tables_out,
                    "compaction completed"
                );
                compacted.notify();
            }
            Ok(_) => {
                // Nothing to compact: the strategy found no work.
            }
            Err(e) => {
                tracing::error!(
                    partition = source.name(),
                    error = %e,
                    "compaction failed"
                );
            }
        }
    }
}

#[cfg(all(test, feature = "columnar"))]
pub(crate) mod listed_pass;
#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
