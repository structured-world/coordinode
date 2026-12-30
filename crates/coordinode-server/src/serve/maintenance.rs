//! The periodic work a node does on its own store: the integrity scrub with
//! the repair of what it finds, and the local checkpoints the repair falls
//! back to. Each node works on its own disk alone, so neither needs a leader
//! or shared state; the I/O is blocking and runs off the async runtime.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use coordinode_raft::cluster::RaftNode;
use coordinode_replicate::{PieceEncoding, RepairError, SegmentInstaller};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::rebuild::checkpoint_dirs;
use coordinode_storage::engine::scope::TreeId;
use coordinode_storage::scrub::{ScrubConfig, ScrubReport, scrub_all};

/// Delay before a periodic task's first run: `node_id mod 16` sixteenths of
/// its interval, so a fleet does not run it in lockstep. The product is at
/// most the interval itself, so it cannot overflow.
fn startup_jitter(interval: Duration, node_id: u64) -> Duration {
    // Below 16, so the conversion is lossless.
    let slot = (node_id % 16) as u32;
    interval / 16 * slot
}

/// Ticks every `interval`, the first one after this node's startup jitter.
async fn staggered(interval: Duration, node_id: u64) -> tokio::time::Interval {
    tokio::time::sleep(startup_jitter(interval, node_id)).await;
    let mut ticker = tokio::time::interval(interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    ticker
}

/// The background integrity scrub: verifies every tree of the store, throttled
/// by its configuration so it yields to production traffic, and repairs the
/// trees it finds damaged.
pub(super) struct Scrub {
    engine: Arc<StorageEngine>,
    /// Names the peers to repair from, and holds the log a rebuild replays.
    raft: Arc<RaftNode>,
    installer: Arc<SegmentInstaller>,
    config: ScrubConfig,
}

impl Scrub {
    pub(super) fn new(
        engine: Arc<StorageEngine>,
        raft: Arc<RaftNode>,
        config: ScrubConfig,
    ) -> Self {
        Self {
            installer: Arc::new(SegmentInstaller::new(Arc::clone(&engine))),
            engine,
            raft,
            config,
        }
    }

    /// Scrub every configured interval until the process ends.
    pub(super) async fn run(self, node_id: u64) {
        let mut ticker = staggered(self.config.interval, node_id).await;
        loop {
            ticker.tick().await;
            self.pass().await;
        }
    }

    /// Verify every tree once and repair the damaged ones.
    async fn pass(&self) {
        let engine = Arc::clone(&self.engine);
        let config = self.config.clone();
        let report = match tokio::task::spawn_blocking(move || scrub_all(&engine, &config)).await {
            Ok(Ok(report)) => report,
            Ok(Err(e)) => {
                tracing::warn!(%e, "background scrub failed");
                return;
            }
            Err(e) => {
                tracing::warn!(%e, "background scrub task panicked");
                return;
            }
        };
        record(&report);
        let damaged = self.damaged_trees(&report);
        if damaged.is_empty() {
            tracing::info!(
                blocks = report.blocks_checked,
                ssts = report.sst_files_checked,
                duration_ms = report.duration.as_millis(),
                "background scrub clean"
            );
        }
        for tree in damaged {
            if !self.pull_from_peers(tree).await {
                self.rebuild_from_checkpoint(tree).await;
            }
        }
    }

    /// The trees `report` found corrupt, and those a rebuild a crash
    /// interrupted or the store's open left with an unknown part of their
    /// data: such a tree scrubs clean, so only its intent or the open's
    /// report says so. The consensus log's own tree is not among the
    /// latter: it is copied from no peer, and its records have a second copy.
    fn damaged_trees(&self, report: &ScrubReport) -> BTreeSet<TreeId> {
        let mut damaged = BTreeSet::new();
        for err in &report.errors {
            tracing::error!(
                tree = %err.tree,
                detail = %err.message,
                "scrub detected corruption"
            );
            damaged.insert(err.tree);
        }
        match self.engine.pending_rebuilds() {
            Ok(pending) => {
                for id in pending {
                    tracing::error!(tree = %id, "tree rebuild was interrupted");
                    damaged.insert(id);
                }
            }
            Err(e) => tracing::warn!(%e, "reading rebuild intents failed"),
        }
        for repair in self.engine.owed_open_repairs() {
            if repair.tree.part != Partition::Raft {
                tracing::error!(tree = %repair.tree, "the store's open repaired the tree with a loss");
                damaged.insert(repair.tree);
            }
        }
        damaged
    }

    /// Pull `tree` afresh from the group's other members, as they stand now,
    /// and install it in place of the damaged one. Peers serve the same
    /// partition of the same namespace, so a namespace's corruption is
    /// repaired from its own copies and no other.
    ///
    /// `false` when no peer can serve it, or the node stands alone. A repair
    /// that failed otherwise is logged and left to the next pass.
    async fn pull_from_peers(&self, tree: TreeId) -> bool {
        let Some((links, peers)) = coordinode_embed::replication::segment_peers(&self.raft) else {
            return false;
        };
        let pulled = self
            .installer
            .repair_tree(&links, &peers, tree, 1 << 20, PieceEncoding::None)
            .await;
        match pulled {
            Ok(bytes) => {
                metrics::counter!("coordinode_scrub_repairs_total").increment(1);
                tracing::info!(%tree, bytes, "repaired tree from peers");
            }
            Err(RepairError::NoSource(_)) => return false,
            Err(e) => tracing::warn!(%tree, %e, "tree repair failed"),
        }
        true
    }

    /// Rebuild `tree` from the newest local checkpoint it can be rebuilt from
    /// and the Raft log, with the applies paused.
    async fn rebuild_from_checkpoint(&self, tree: TreeId) {
        let raft = Arc::clone(&self.raft);
        let root = self.engine.checkpoint_root();
        let rebuilt = tokio::task::spawn_blocking(move || {
            let dirs = checkpoint_dirs(&root).map_err(|e| e.to_string())?;
            for (_, base) in dirs.iter().rev() {
                match raft.rebuild_tree_from_checkpoint(base, tree) {
                    Ok(()) => return Ok(()),
                    Err(e) => {
                        tracing::warn!(%tree, checkpoint = %base.display(), %e, "WAL-replay repair failed");
                    }
                }
            }
            Err("no checkpoint to rebuild it from".to_owned())
        })
        .await;
        match rebuilt {
            Ok(Ok(())) => {
                metrics::counter!("coordinode_scrub_wal_repairs_total").increment(1);
                tracing::info!(%tree, "repaired tree by WAL replay from checkpoint");
            }
            Ok(Err(e)) => tracing::warn!(%tree, %e, "tree left owed its repair"),
            Err(e) => tracing::warn!(%tree, %e, "WAL-replay repair task panicked"),
        }
    }
}

/// Set the scrub series from a finished pass.
fn record(report: &ScrubReport) {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    metrics::gauge!("coordinode_scrub_last_timestamp_seconds").set(now);
    metrics::gauge!("coordinode_scrub_duration_seconds").set(report.duration.as_secs_f64());
    metrics::gauge!("coordinode_scrub_blocks_checked").set(report.blocks_checked as f64);
    metrics::counter!("coordinode_scrub_pages_scanned_total").increment(report.blocks_checked);
    if report.has_errors() {
        metrics::counter!("coordinode_scrub_errors_total").increment(report.errors.len() as u64);
    }
}

/// The periodic local checkpoints: the base a damaged tree is rebuilt from
/// when no healthy replica can serve it.
pub(super) struct Checkpoints {
    pub(super) engine: Arc<StorageEngine>,
    /// How many of the newest are kept.
    pub(super) keep: usize,
    pub(super) interval: Duration,
}

impl Checkpoints {
    /// Write one every interval until the process ends.
    pub(super) async fn run(self, node_id: u64) {
        let mut ticker = staggered(self.interval, node_id).await;
        loop {
            ticker.tick().await;
            // A checkpoint copies the store to disk; with the disk below its
            // reserve it waits for the next tick.
            if self.engine.space().is_paused() {
                tracing::warn!("periodic checkpoint skipped: disk below its free-space reserve");
                continue;
            }
            self.write().await;
        }
    }

    /// Write one checkpoint and drop those past the ones kept.
    async fn write(&self) {
        let engine = Arc::clone(&self.engine);
        let keep = self.keep;
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let written = tokio::task::spawn_blocking(move || engine.create_rebuild_base(keep)).await;
        match written {
            Ok(Ok(path)) => {
                metrics::counter!("coordinode_checkpoint_total").increment(1);
                metrics::gauge!("coordinode_checkpoint_last_timestamp_seconds")
                    .set(now_secs as f64);
                tracing::info!(checkpoint = %path.display(), "checkpoint written");
            }
            Ok(Err(e)) => {
                metrics::counter!("coordinode_checkpoint_failures_total").increment(1);
                tracing::warn!(%e, "periodic checkpoint failed");
            }
            Err(e) => tracing::warn!(%e, "checkpoint task panicked"),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
