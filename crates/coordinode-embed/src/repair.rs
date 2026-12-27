//! Embedded checkpoint + WAL-replay-repair.
//!
//! Single-node / embedded deployments have no replica to repair a corrupt
//! partition from, so the durability story is: detect corruption (scrub) and
//! rebuild from the last checkpoint plus the retained oplog journal. This
//! module wires the storage primitives together:
//!
//! - [`create_checkpoint`] snapshots a repair base (and copies the oplog into
//!   it) under `<data_dir>/checkpoints/ckpt-<n>`.
//! - [`verify_and_repair`] scrubs every partition and, for each corrupt one,
//!   rebuilds it from the latest checkpoint plus the oplog entries recorded
//!   after that checkpoint's cursor.
//!
//! Same-disk checkpoints protect against localized corruption only; whole-disk
//! loss requires an off-device backup (PITR).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use coordinode_core::schema::definition::encode_label_current_revision_key;
use coordinode_core::txn::wake::Wake;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::rebuild::{CHECKPOINT_PREFIX, Rebuild, RebuildRefusal};
pub use coordinode_storage::engine::rebuild::{checkpoint_root, latest_checkpoint};
use coordinode_storage::engine::scope::{NamespaceId, Scope, TreeId};
use coordinode_storage::error::{StorageError, StorageResult};
use coordinode_storage::scrub::{ScrubConfig, scrub_all_except};

/// Create a checkpoint (repair base + oplog copy) under `root`, named
/// `ckpt-<next>` with a monotonic zero-padded index so lexical order = age
/// order. Returns the new checkpoint path.
pub fn create_checkpoint(engine: &StorageEngine, root: &Path) -> StorageResult<PathBuf> {
    std::fs::create_dir_all(root)
        .map_err(|e| StorageError::Io(format!("create checkpoint root {root:?}: {e}")))?;
    loop {
        let next = coordinode_storage::engine::rebuild::checkpoint_dirs(root)?
            .last()
            .map(|(idx, _)| idx + 1)
            .unwrap_or(0);
        let target = root.join(format!("{CHECKPOINT_PREFIX}{next:020}"));
        match engine.create_checkpoint(&target) {
            Ok(_) => return Ok(target),
            // A concurrent checkpoint took the name between the listing and
            // the claim; the next listing sees it and moves past it.
            Err(StorageError::TargetExists { .. }) => {}
            Err(e) => return Err(e),
        }
    }
}

/// Delete all but the newest `keep` checkpoints under `root`. `keep == 0` is
/// treated as `1` (never prune the only base). Returns the number removed.
/// What a removed checkpoint alone held is given back to `engine`'s owned
/// footprint; files it shared with the live store by hard link stay charged.
pub fn prune_checkpoints(engine: &StorageEngine, root: &Path, keep: usize) -> StorageResult<usize> {
    let keep = keep.max(1);
    let all = coordinode_storage::engine::rebuild::checkpoint_dirs(root)?;
    if all.len() <= keep {
        return Ok(0);
    }
    let remove_count = all.len() - keep;
    let mut removed = 0;
    for (_, path) in all.into_iter().take(remove_count) {
        if let Err(e) = std::fs::remove_dir_all(&path) {
            // What the removal left on disk stays charged.
            engine.footprints().removed_partly(&path);
            return Err(StorageError::Io(format!("prune checkpoint {path:?}: {e}")));
        }
        engine.footprints().removed_tree(&path);
        removed += 1;
    }
    Ok(removed)
}

/// Outcome of a [`verify_and_repair`] pass.
#[derive(Debug, Clone, Default)]
pub struct RepairReport {
    /// Distinct trees needing a rebuild, of the system set or of any
    /// namespace: found corrupt by the scrub, or structurally repaired at
    /// engine open with data loss (in tree order).
    pub corrupt_trees: Vec<TreeId>,
    /// Trees actually rebuilt from a checkpoint this pass.
    pub repaired: Vec<TreeId>,
    /// Trees left as they were because the checkpoint and the journal cannot
    /// prove their state, with the reason.
    pub refused_trees: Vec<(TreeId, RebuildRefusal)>,
    /// `STORAGE COLUMNAR` tables needing a rebuild, with their namespace:
    /// structurally repaired at engine open with data loss, or a rebuild cut
    /// short.
    pub corrupt_tables: Vec<(NamespaceId, String)>,
    /// Tables actually rebuilt from a checkpoint this pass.
    pub repaired_tables: Vec<(NamespaceId, String)>,
    /// Tables left as they were because the checkpoint and the journal cannot
    /// prove their state, with the reason. Each stays reported until a later
    /// pass rebuilds it or it is restored from an off-device backup.
    pub refused_tables: Vec<((NamespaceId, String), RebuildRefusal)>,
    /// The subset of [`repaired`](Self::repaired) restored range-scoped:
    /// only the key ranges the open-time salvage dropped were cleared and
    /// rebuilt, leaving every other SST untouched. Trees repaired by a full
    /// rebuild (scrub-detected corruption, or an unscopable loss) are listed
    /// in `repaired` only.
    pub scoped: Vec<TreeId>,
    /// The checkpoint used as the rebuild base, if repair ran.
    pub checkpoint_used: Option<PathBuf>,
    /// `true` if nothing is left to rebuild within [`checked`](Self::checked):
    /// the check after the repair found no corruption there and no rebuild
    /// was refused. Trivially `true` when nothing was owed in the first
    /// place.
    pub clean_after: bool,
    /// What the pass read in full to find corruption and to check its
    /// repairs: the whole store, or only what it rebuilt.
    pub checked: CheckedScope,
}

/// What a repair pass read in full.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CheckedScope {
    /// Every partition, before the repair to find corruption and after it to
    /// check it: [`verify_and_repair`].
    #[default]
    Store,
    /// Only the partitions the pass rebuilt, after it rebuilt them: the
    /// repair an open runs for what it knows it owes
    /// ([`repair_owed_on_open`]). A clean report then says nothing about
    /// the partitions it did not rebuild.
    Repaired,
}

impl RepairReport {
    /// `true` if nothing is left to rebuild within
    /// [`checked`](Self::checked): either nothing was owed, or every rebuild
    /// ran and the check after it passed.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.clean_after
    }
}

/// Scrub every partition; rebuild each corrupt one from the latest checkpoint
/// plus oplog replay, along with everything [`repair_owed_on_open`] rebuilds.
/// A partition whose tree was structurally repaired at engine open with data
/// loss counts as corrupt too, even though it now scrubs clean, and so does
/// one whose previous rebuild a crash interrupted. A no-op (clean report)
/// when no source flags anything.
///
/// If corruption is found but no checkpoint exists, the report lists the
/// corrupt partitions with `clean_after = false` and an empty `repaired` set —
/// the operator must restore from an off-device backup.
pub fn verify_and_repair(
    engine: &StorageEngine,
    checkpoint_root: &Path,
) -> StorageResult<RepairReport> {
    #[cfg(test)]
    FULL_CHECKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // The open verified the Schema tree before it read it; a version it has
    // not changed since is not verified again.
    let verified = |id: TreeId| engine.verified_at_open(id.part);
    let scrub = scrub_all_except(engine, &ScrubConfig::default(), verified)?;
    let found: Vec<TreeId> = scrub.errors.iter().map(|e| e.tree).collect();
    repair(engine, checkpoint_root, found, CheckedScope::Store)
}

/// Test builds only: how many full checks ([`verify_and_repair`]) this
/// process ran, so a test can tell whether an open ran one.
#[cfg(test)]
pub(crate) static FULL_CHECKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Rebuild what the store already knows it owes, without reading the store
/// to find more: a rebuild a crash cut short (partition or table), and what
/// the open's structural repair salvaged with loss (the dropped key ranges
/// when it could scope them, the partition otherwise, and lossy tables).
/// Each rebuild is checked by a scrub of the partition it rebuilt only. A
/// store with nothing owed reads nothing. The open runs this; a full check
/// is [`verify_and_repair`], which the background scrub or an operator asks
/// for.
///
/// What is owed and cannot be rebuilt (no checkpoint, or one the journal
/// cannot carry forward) is reported, with `clean_after = false`.
pub fn repair_owed_on_open(
    engine: &StorageEngine,
    checkpoint_root: &Path,
) -> StorageResult<RepairReport> {
    repair(engine, checkpoint_root, Vec::new(), CheckedScope::Repaired)
}

/// The engine bound to the namespace tree `id` belongs to, which rebuilds it:
/// a tree of the system set is rebuilt through any namespace's engine, its
/// partition resolving to the system set's tree there.
fn engine_of(engine: &StorageEngine, id: TreeId) -> StorageResult<StorageEngine> {
    match id.scope {
        Scope::System => Ok(engine.clone()),
        Scope::Namespace(namespace) => engine.deployment().engine(namespace),
    }
}

/// The rebuild both passes share: the trees `found` corrupt, of any
/// namespace, with what the store knows it owes, from the latest checkpoint
/// and the journal; then the check `checked` names.
fn repair(
    engine: &StorageEngine,
    checkpoint_root: &Path,
    found: Vec<TreeId>,
    checked: CheckedScope,
) -> StorageResult<RepairReport> {
    let verified = |id: TreeId| engine.verified_at_open(id.part);
    let mut full = found;
    // A rebuild cut short by a crash left its tree holding an unknown part of
    // its data; the tree scrubs clean, so only its intent says so.
    full.extend(engine.pending_rebuilds()?);
    full.sort();
    full.dedup();

    // A tree structurally repaired at open with a LOSSY replay scope reads
    // checksum-clean afterwards (salvage rewrote it through the normal table
    // writer), so the scrub cannot see the dropped key ranges. The engine's
    // open-repair record is the only evidence of that loss. When every loss
    // is key-scopable the rebuild is range-scoped (cost proportional to the
    // loss); an unscopable loss, or a tree the scrub also flagged, takes the
    // full rebuild.
    let mut scoped_jobs: Vec<(TreeId, Vec<coordinode_storage::engine::core::KeyRange>)> =
        Vec::new();
    for r in engine.open_repairs() {
        if !r.is_lossy() || full.contains(&r.tree) {
            continue;
        }
        match r.scoped_ranges() {
            Some(ranges) if !ranges.is_empty() => scoped_jobs.push((r.tree, ranges)),
            _ => full.push(r.tree),
        }
    }
    full.sort();
    full.dedup();

    let mut corrupt: Vec<TreeId> = full.clone();
    corrupt.extend(scoped_jobs.iter().map(|(id, _)| *id));
    corrupt.sort();
    corrupt.dedup();

    // A columnar table repaired with loss at open, or whose rebuild a crash
    // cut short, is rebuilt from the checkpoint as a partition is.
    let mut corrupt_tables = engine.lossy_tables();
    corrupt_tables.extend(engine.pending_table_rebuilds()?);
    corrupt_tables.sort();
    corrupt_tables.dedup();

    if corrupt.is_empty() && corrupt_tables.is_empty() {
        return Ok(RepairReport {
            clean_after: true,
            checked,
            ..RepairReport::default()
        });
    }

    let Some(checkpoint) = latest_checkpoint(checkpoint_root)? else {
        tracing::error!(
            ?corrupt,
            ?corrupt_tables,
            "corruption detected but no checkpoint exists; restore from backup"
        );
        return Ok(RepairReport {
            corrupt_trees: corrupt,
            corrupt_tables,
            clean_after: false,
            checked,
            ..RepairReport::default()
        });
    };

    // One floor + oplog slice covers every tree's replay-forward; each
    // rebuild skips what its checkpoint tree already holds.
    let from = engine.checkpoint_replay_floor(&checkpoint)?;
    let oplog_since = engine.oplog_read_since(from)?.unwrap_or_default();

    let mut repaired = Vec::with_capacity(corrupt.len());
    let mut scoped = Vec::with_capacity(scoped_jobs.len());
    let mut refused_trees = Vec::new();
    let mut refuse = |id: TreeId, reason: RebuildRefusal| {
        tracing::error!(
            tree = %id,
            %reason,
            "tree not rebuilt: its state cannot be proved; restore from backup"
        );
        refused_trees.push((id, reason));
    };
    for &id in &full {
        match engine_of(engine, id)?.repair_partition_from_checkpoint(
            &checkpoint,
            &oplog_since,
            id.part,
        )? {
            Rebuild::Rebuilt { .. } => repaired.push(id),
            Rebuild::Refused(reason) => refuse(id, reason),
        }
    }
    for (id, ranges) in &scoped_jobs {
        match engine_of(engine, *id)?.repair_partition_ranges_from_checkpoint(
            &checkpoint,
            &oplog_since,
            id.part,
            ranges,
        )? {
            Rebuild::Rebuilt { .. } => {
                repaired.push(*id);
                scoped.push(*id);
            }
            Rebuild::Refused(reason) => refuse(*id, reason),
        }
    }
    let mut repaired_tables = Vec::with_capacity(corrupt_tables.len());
    let mut refused_tables = Vec::new();
    for table in &corrupt_tables {
        let (namespace, id) = table;
        // A columnar table's name is its label's, and its catalog entry is
        // the label's current-revision pointer: CREATE, ALTER and DROP all
        // write it.
        let name = coordinode_storage::columnar::table_of_tree(id);
        let catalog_keys = [encode_label_current_revision_key(name)];
        match engine
            .deployment()
            .engine(*namespace)?
            .repair_table_from_checkpoint(&checkpoint, &oplog_since, id, &catalog_keys)?
        {
            Rebuild::Rebuilt { .. } => repaired_tables.push(table.clone()),
            Rebuild::Refused(reason) => {
                tracing::error!(
                    table = %id,
                    %namespace,
                    %reason,
                    "table not rebuilt: its state cannot be proved; restore from backup"
                );
                refused_tables.push((table.clone(), reason));
            }
        }
    }

    // The check after the repair: the whole store for a full pass; for the
    // open's, the trees it rebuilt and nothing else.
    let unchecked = |id: TreeId| match checked {
        CheckedScope::Store => verified(id),
        CheckedScope::Repaired => !repaired.contains(&id) || verified(id),
    };
    let after_clean = match checked {
        CheckedScope::Repaired if repaired.is_empty() => true,
        _ => !scrub_all_except(engine, &ScrubConfig::default(), unchecked)?.has_errors(),
    };
    Ok(RepairReport {
        corrupt_trees: corrupt,
        repaired,
        corrupt_tables,
        repaired_tables,
        clean_after: after_clean && refused_trees.is_empty() && refused_tables.is_empty(),
        refused_trees,
        refused_tables,
        scoped,
        checkpoint_used: Some(checkpoint),
        checked,
    })
}

/// Tuning for the optional background checkpoint scheduler.
#[derive(Debug, Clone)]
pub struct CheckpointSchedulerConfig {
    /// How often to take a checkpoint.
    pub interval: Duration,
    /// How many recent checkpoints to retain (older ones are pruned).
    pub keep: usize,
}

impl Default for CheckpointSchedulerConfig {
    fn default() -> Self {
        Self {
            interval: Duration::from_secs(3600),
            keep: 3,
        }
    }
}

/// A background thread that periodically checkpoints the engine, prunes old
/// checkpoints, and purges expired oplog segments. Opt-in — an embedded app
/// constructs one and holds it; dropping it stops and joins the thread.
///
/// Off by default: deployments that do not want a repair base (or take
/// checkpoints manually via [`Database::checkpoint`](crate::Database::checkpoint))
/// simply never start it.
pub struct CheckpointScheduler {
    shutdown: Arc<AtomicBool>,
    wake: Arc<Wake>,
    handle: Option<JoinHandle<()>>,
}

impl CheckpointScheduler {
    /// Start the scheduler against `engine` rooted at `data_dir`.
    pub fn start(
        engine: Arc<StorageEngine>,
        data_dir: PathBuf,
        cfg: CheckpointSchedulerConfig,
    ) -> Self {
        let shutdown = Arc::new(AtomicBool::new(false));
        let wake = Arc::new(Wake::default());
        let stop = Arc::clone(&shutdown);
        let stopped = Arc::clone(&wake);
        let root = checkpoint_root(&data_dir);
        let handle = std::thread::Builder::new()
            .name("coordinode-checkpoint".into())
            .spawn(move || {
                stopped.bind();
                let mut next = Instant::now() + cfg.interval;
                while !stop.load(Ordering::Relaxed) {
                    // Asleep for the whole interval; the drop interrupts it.
                    let now = Instant::now();
                    if now < next {
                        stopped.wait(Some(next - now));
                        continue;
                    }
                    next = now + cfg.interval;
                        if let Err(e) = create_checkpoint(&engine, &root) {
                            tracing::error!(error = %e, "scheduled checkpoint failed");
                        }
                        if let Err(e) = prune_checkpoints(&engine, &root, cfg.keep) {
                            tracing::warn!(error = %e, "checkpoint prune failed");
                        }
                        let now = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .map(|d| d.as_secs())
                            .unwrap_or(0);
                        // The repair floor: keep every entry the latest
                        // checkpoint's trees may lack so a rebuild can always
                        // roll forward from that base.
                        let keep_from = match latest_checkpoint(&root).and_then(|latest| {
                            latest
                                .map(|c| engine.checkpoint_replay_floor(&c))
                                .transpose()
                        }) {
                            Ok(Some(floor)) => floor,
                            Err(e) => {
                                tracing::warn!(error = %e, "checkpoint replay floor unreadable; skipping oplog purge");
                                continue;
                            }
                            Ok(None) => u64::MAX,
                        };
                        if let Err(e) = engine.oplog_purge_expired(now, keep_from) {
                            tracing::warn!(error = %e, "oplog purge failed");
                        }
                }
            });
        let handle = match handle {
            Ok(h) => Some(h),
            Err(e) => {
                tracing::error!(error = %e, "failed to spawn checkpoint scheduler thread");
                None
            }
        };
        Self {
            shutdown,
            wake,
            handle,
        }
    }
}

impl Drop for CheckpointScheduler {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        self.wake.interrupt();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
