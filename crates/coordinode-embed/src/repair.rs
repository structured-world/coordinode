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
//!   after that checkpoint's cursor, or from the journal alone when it holds
//!   the whole history.
//!
//! The payloads of the BlobStore and the exact vectors are written past the
//! journal, so neither source tells what their trees held. The BlobStore's
//! catalog and the nodes do: each payload they name is taken from the tree or
//! the checkpoint, wherever a whole copy of it is left, and each vector from
//! its node.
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
use coordinode_query::index::vector_repair::repair_vectors;
use coordinode_storage::blob::repair::repair_payloads;
use coordinode_storage::engine::core::{KeyRange, StorageEngine};
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::rebuild::{
    CHECKPOINT_PREFIX, Rebuild, RebuildExtent, RebuildRefusal, RetainedJournal,
};
pub use coordinode_storage::engine::rebuild::{checkpoint_root, latest_checkpoint};
use coordinode_storage::engine::scope::{NamespaceId, Scope, TreeId};
use coordinode_storage::error::{StorageError, StorageResult};
use coordinode_storage::oplog::entry::OplogEntry;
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
    /// Trees actually rebuilt this pass: from the checkpoint, from the
    /// journal alone, or, for payloads and exact vectors, from the records
    /// that name them.
    pub repaired: Vec<TreeId>,
    /// Trees whose state no source at hand gives, with the reason. What such
    /// a tree still has is left in it.
    pub refused_trees: Vec<(TreeId, RebuildRefusal)>,
    /// `STORAGE COLUMNAR` tables needing a rebuild, with their namespace:
    /// structurally repaired at engine open with data loss, or a rebuild cut
    /// short.
    pub corrupt_tables: Vec<(NamespaceId, String)>,
    /// Tables actually rebuilt this pass, as trees are.
    pub repaired_tables: Vec<(NamespaceId, String)>,
    /// Tables left as they were because the checkpoint and the journal cannot
    /// prove their state, with the reason. Each stays reported until a later
    /// pass rebuilds it or it is restored from an off-device backup.
    pub refused_tables: Vec<((NamespaceId, String), RebuildRefusal)>,
    /// The subset of [`repaired`](Self::repaired) restored range-scoped:
    /// only the key ranges the open-time salvage dropped were cleared and
    /// rebuilt, leaving every other SST untouched. Trees repaired by a full
    /// rebuild (scrub-detected corruption, one found by the time the ranges
    /// were to be rebuilt included, or an unscopable loss) are listed in
    /// `repaired` only.
    pub scoped: Vec<TreeId>,
    /// The checkpoint tried first as the rebuild base, if repair ran and
    /// there was one.
    pub checkpoint_used: Option<PathBuf>,
    /// `true` if nothing is left to rebuild within [`checked`](Self::checked):
    /// every rebuild ran, read back whole what it wrote, and none was refused.
    /// Trivially `true` when nothing was owed in the first place.
    pub clean_after: bool,
    /// What the pass read in full besides the trees and tables it rebuilt:
    /// the whole store to find corruption, or nothing.
    pub checked: CheckedScope,
}

/// What a repair pass read in full.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CheckedScope {
    /// Every partition, to find corruption, and what was rebuilt:
    /// [`verify_and_repair`].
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
    /// ran and read back whole.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.clean_after
    }

    /// The error that names the first tree or table of the store at `dir`
    /// this pass could not rebuild; `None` when it rebuilt all it owed.
    pub(crate) fn unrecoverable(&self, dir: &Path) -> Option<StorageError> {
        let tree = self
            .refused_trees
            .first()
            .map(|(id, reason)| (id.to_string(), *reason));
        let (tree, reason) = tree.or_else(|| {
            let ((namespace, id), reason) = self.refused_tables.first()?;
            Some((format!("{id} columnar table of {namespace}"), *reason))
        })?;
        Some(StorageError::TreeUnrecoverable {
            path: dir.display().to_string(),
            tree,
            reason,
        })
    }
}

/// Scrub every partition; rebuild each corrupt one from the latest checkpoint
/// plus oplog replay, along with everything [`repair_owed_on_open`] rebuilds.
/// A partition whose tree was structurally repaired at engine open with data
/// loss counts as corrupt too, even though it now scrubs clean, and so does
/// one whose previous rebuild a crash interrupted. A no-op (clean report)
/// when no source flags anything.
///
/// Where no checkpoint proves a tree's state, it is rebuilt from the journal
/// alone when that still holds everything since the tree's namespace was
/// created. A tree neither proves is reported as refused, with
/// `clean_after = false`, and left as it was: the loss is recorded, the next
/// open refuses the store until it is made good, and the operator restores
/// from an off-device backup.
///
/// Neither proves anything of blob payloads and exact vectors, which are
/// written past the journal. A payload the BlobStore's catalog names is taken
/// from the tree or the checkpoint, wherever a whole copy is left, and a
/// vector from its node. One left nowhere refuses the tree as above. An
/// upload whose payload was lost before it was published can no longer be
/// published: its caller is told so and uploads again.
///
/// # Errors
///
/// [`StorageError::RebuildDamaged`] when a rebuilt tree or table does not read
/// back whole: its rebuild stays owed, with what it is made from, and the next
/// open runs it again. [`StorageError::Io`] when a file could not be read for
/// a reason that says nothing of its bytes (its permissions, too many files
/// open): nothing is rebuilt then, and the trees found corrupt stay recorded,
/// for the next check or open to rebuild. A read or write failure of the store
/// otherwise.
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
    let mut found: Vec<TreeId> = scrub
        .errors
        .iter()
        .filter(|e| e.corrupt)
        .map(|e| e.tree)
        .collect();
    found.sort();
    found.dedup();
    // Before the first rebuild: the next open, which reads no tree in full,
    // would take up as whole each one the repair is refused, fails or is cut
    // short of. A rebuild that is done removes its tree's record. One that
    // stands already may be of a repair of some ranges, which removes it at
    // its end unless it is told of this damage beside them.
    for id in &found {
        engine.owe_rebuild(*id)?;
    }
    // A file that could not be read is neither whole nor damaged: its tree is
    // not replaced for it, and the store is not reported clean.
    if let Some(unread) = scrub.errors.iter().find(|e| !e.corrupt) {
        return Err(StorageError::Io(format!(
            "tree {} could not be checked in full: {}",
            unread.tree, unread.message
        )));
    }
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
/// Each rebuild reads back what it wrote, and nothing else. A
/// store with nothing owed reads nothing. The open runs this; a full check
/// is [`verify_and_repair`], which the background scrub or an operator asks
/// for.
///
/// What is owed and cannot be rebuilt from any source [`verify_and_repair`]
/// names is reported as refused, with `clean_after = false`; the open then
/// refuses the store.
///
/// # Errors
///
/// As [`verify_and_repair`].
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

/// The shard the nodes of a store of its own are in.
pub(crate) const NODE_SHARD: u16 = 1;

/// The trees whose records say what a tree of `part` holds, when that is
/// written past the journal; `None` for one the journal tells of.
fn records_of(part: Partition) -> Option<&'static [Partition]> {
    match part {
        Partition::Blob => Some(&[Partition::BlobRef]),
        Partition::VectorF32 => Some(&[Partition::Node, Partition::Schema]),
        _ => None,
    }
}

/// A tree to rebuild.
struct TreeJob {
    tree: TreeId,
    /// The key ranges the loss is known to lie in, when it is.
    ranges: Option<Vec<KeyRange>>,
    /// Whether the tree may hold files that do not read, or a rebuild cut
    /// short: one the open salvaged reads whole, only short of what it lost.
    damaged: bool,
}

/// What gave a rebuild its data, and how much of the tree it restored.
enum Source {
    /// The latest checkpoint, carried forward by the journal.
    Checkpoint(RebuildExtent),
    /// The journal alone, which holds the whole history.
    Journal(RebuildExtent),
    /// The store's records of what the tree holds, which is written past the
    /// journal: each value from wherever a whole copy of it is left.
    Records(RebuildExtent),
    /// Nothing at hand proves the state, and the tree is as it was: what
    /// refused it, the checkpoint where there is one.
    Neither(RebuildRefusal),
}

/// What a repair pass rebuilds from: the latest checkpoint first, and where
/// it is missing or cannot prove a tree's state, the journal alone.
struct Sources {
    /// With the journal from its replay floor on, for every tree rebuilt from
    /// it: each rebuild skips what its checkpoint tree already holds.
    checkpoint: Option<(PathBuf, Vec<OplogEntry>)>,
    /// Read when the first tree needs it: `None` before, `Some(None)` for a
    /// store without a journal.
    journal: Option<Option<RetainedJournal>>,
}

impl Sources {
    fn find(engine: &StorageEngine, checkpoint_root: &Path) -> StorageResult<Self> {
        let checkpoint = match latest_checkpoint(checkpoint_root)? {
            Some(dir) => {
                let from = engine.checkpoint_replay_floor(&dir)?;
                let since = engine.oplog_read_since(from)?.unwrap_or_default();
                Some((dir, since))
            }
            None => None,
        };
        Ok(Self {
            checkpoint,
            journal: None,
        })
    }

    /// All the journal holds, read once for the pass.
    fn journal(&mut self, engine: &StorageEngine) -> StorageResult<Option<&RetainedJournal>> {
        if self.journal.is_none() {
            self.journal = Some(engine.retained_journal()?);
        }
        Ok(self.journal.as_ref().and_then(Option::as_ref))
    }

    /// Do `job`: whichever source gives what its tree lost, the rest is left
    /// alone. `refused_trees` are the trees this pass could not recover so far.
    fn rebuild_tree(
        &mut self,
        engine: &StorageEngine,
        job: &TreeJob,
        refused_trees: &[(TreeId, RebuildRefusal)],
    ) -> StorageResult<Source> {
        let id = job.tree;
        let ranges = job.ranges.as_deref();
        let own = engine_of(engine, id)?;
        if let Some(records) = records_of(id.part) {
            // Their records say what they hold, and those must be whole.
            let lost = |part: &Partition| {
                let records = own.tree_id(*part);
                refused_trees.iter().any(|(tree, _)| *tree == records)
            };
            if records.iter().any(lost) {
                return Ok(Source::Neither(RebuildRefusal::RecordsLost));
            }
            let checkpoint = self.checkpoint.as_ref().map(|(dir, _)| dir.as_path());
            let rebuilt = if id.part == Partition::Blob {
                repair_payloads(&own, checkpoint, ranges, job.damaged)?
            } else {
                repair_vectors(&own, NODE_SHARD, ranges, job.damaged)?
            };
            return Ok(match rebuilt {
                Rebuild::Rebuilt { extent, .. } => Source::Records(extent),
                Rebuild::Refused(reason) => Source::Neither(reason),
            });
        }
        let mut refused = None;
        if let Some((dir, since)) = &self.checkpoint {
            let rebuilt = match ranges {
                Some(ranges) => {
                    own.repair_partition_ranges_from_checkpoint(dir, since, id.part, ranges)?
                }
                None => own.repair_partition_from_checkpoint(dir, since, id.part)?,
            };
            match rebuilt {
                Rebuild::Rebuilt { extent, .. } => return Ok(Source::Checkpoint(extent)),
                Rebuild::Refused(reason) => refused = Some(reason),
            }
        }
        let Some(journal) = self.journal(engine)? else {
            return Ok(Source::Neither(
                refused.unwrap_or(RebuildRefusal::NoJournal),
            ));
        };
        let rebuilt = match ranges {
            Some(ranges) => own.repair_partition_ranges_from_journal(journal, id.part, ranges)?,
            None => own.repair_partition_from_journal(journal, id.part)?,
        };
        Ok(match rebuilt {
            Rebuild::Rebuilt { extent, .. } => Source::Journal(extent),
            Rebuild::Refused(reason) => Source::Neither(refused.unwrap_or(reason)),
        })
    }

    /// Rebuild columnar table `table` of the namespace `own` is bound to.
    fn rebuild_table(&mut self, own: &StorageEngine, table: &str) -> StorageResult<Source> {
        let mut refused = None;
        if let Some((dir, since)) = &self.checkpoint {
            // A columnar table's name is its label's, and its catalog entry
            // is the label's current-revision pointer: CREATE, ALTER and DROP
            // all write it.
            let name = coordinode_storage::columnar::table_of_tree(table);
            let catalog_keys = [encode_label_current_revision_key(name)];
            match own.repair_table_from_checkpoint(dir, since, table, &catalog_keys)? {
                Rebuild::Rebuilt { extent, .. } => return Ok(Source::Checkpoint(extent)),
                Rebuild::Refused(reason) => refused = Some(reason),
            }
        }
        let Some(journal) = self.journal(own)? else {
            return Ok(Source::Neither(
                refused.unwrap_or(RebuildRefusal::NoJournal),
            ));
        };
        Ok(match own.repair_table_from_journal(journal, table)? {
            Rebuild::Rebuilt { extent, .. } => Source::Journal(extent),
            Rebuild::Refused(reason) => Source::Neither(refused.unwrap_or(reason)),
        })
    }
}

/// The rebuild both passes share: the trees `found` corrupt, of any
/// namespace, with what the store knows it owes, from the latest checkpoint
/// and the journal or the journal alone. `checked` is what the pass read to
/// find them.
fn repair(
    engine: &StorageEngine,
    checkpoint_root: &Path,
    found: Vec<TreeId>,
    checked: CheckedScope,
) -> StorageResult<RepairReport> {
    let mut full = found;
    // A rebuild cut short by a crash left its tree holding an unknown part of
    // its data; the tree scrubs clean, so only its intent says so.
    for id in engine.pending_rebuilds()? {
        if engine.serves_tree(id)? {
            full.push(id);
        }
    }
    full.sort();
    full.dedup();
    let mut jobs: Vec<TreeJob> = full
        .into_iter()
        .map(|tree| TreeJob {
            tree,
            ranges: None,
            damaged: true,
        })
        .collect();

    // A tree structurally repaired at open with a LOSSY replay scope reads
    // checksum-clean afterwards (salvage rewrote it through the normal table
    // writer), so the scrub cannot see the dropped key ranges. The engine's
    // open-repair record is the only evidence of that loss. When every loss
    // is key-scopable the rebuild is range-scoped (cost proportional to the
    // loss); an unscopable loss, or a tree the scrub also flagged, takes the
    // full rebuild.
    for r in engine.owed_open_repairs() {
        if jobs.iter().any(|job| job.tree == r.tree) || !engine.serves_tree(r.tree)? {
            continue;
        }
        jobs.push(TreeJob {
            tree: r.tree,
            ranges: r.scoped_ranges().filter(|ranges| !ranges.is_empty()),
            damaged: false,
        });
    }
    // The records come before the trees they say the content of.
    jobs.sort_by_key(|job| (records_of(job.tree.part).is_some(), job.tree));

    let mut corrupt: Vec<TreeId> = jobs.iter().map(|job| job.tree).collect();
    corrupt.sort();

    // A columnar table repaired with loss at open, or whose rebuild a crash
    // cut short, is rebuilt as a partition is.
    let mut damaged_tables = engine.lossy_tables();
    damaged_tables.extend(engine.pending_table_rebuilds()?);
    damaged_tables.sort();
    damaged_tables.dedup();
    let mut corrupt_tables = Vec::with_capacity(damaged_tables.len());
    for table in damaged_tables {
        if engine.serves_tree(TreeId::namespace(table.0, Partition::Schema))? {
            corrupt_tables.push(table);
        }
    }

    if corrupt.is_empty() && corrupt_tables.is_empty() {
        return Ok(RepairReport {
            clean_after: true,
            checked,
            ..RepairReport::default()
        });
    }

    let mut sources = Sources::find(engine, checkpoint_root)?;
    let mut repaired = Vec::with_capacity(corrupt.len());
    let mut scoped = Vec::new();
    let mut refused_trees = Vec::new();
    for job in &jobs {
        match sources.rebuild_tree(engine, job, &refused_trees)? {
            Source::Checkpoint(extent) | Source::Journal(extent) | Source::Records(extent) => {
                repaired.push(job.tree);
                if extent == RebuildExtent::Ranges {
                    scoped.push(job.tree);
                }
            }
            Source::Neither(reason) => {
                tracing::error!(
                    tree = %job.tree,
                    %reason,
                    "tree not rebuilt: its state cannot be proved; restore from backup"
                );
                refused_trees.push((job.tree, reason));
            }
        }
    }
    // A catalog made whole tells which of the trees the open missed are
    // declared tables': they are rebuilt in this pass, before anything takes
    // the store for repaired or lets the journal go.
    for tree in &repaired {
        let (Scope::Namespace(namespace), Partition::Schema) = (tree.scope, tree.part) else {
            continue;
        };
        for id in engine.deployment().engine(namespace)?.lost_tables()? {
            let table = (namespace, id);
            if !corrupt_tables.contains(&table) {
                corrupt_tables.push(table);
            }
        }
    }
    let mut repaired_tables = Vec::with_capacity(corrupt_tables.len());
    let mut refused_tables = Vec::new();
    for table in &corrupt_tables {
        let (namespace, id) = table;
        let own = engine.deployment().engine(*namespace)?;
        // The catalog tells which table a tree is of, once it is whole.
        let schema = TreeId::namespace(*namespace, Partition::Schema);
        if refused_trees.iter().all(|(id, _)| *id != schema) && own.forget_left_table(id)? {
            continue;
        }
        match sources.rebuild_table(&own, id)? {
            Source::Checkpoint(_) | Source::Journal(_) | Source::Records(_) => {
                repaired_tables.push(table.clone());
            }
            Source::Neither(reason) => {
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

    // Each rebuild read its result back before it was done. What another pass
    // found damaged meanwhile, beside a range repaired here, is still owed.
    let mut owed = false;
    for id in engine.pending_rebuilds()? {
        owed |= engine.serves_tree(id)?;
    }
    Ok(RepairReport {
        corrupt_trees: corrupt,
        repaired,
        corrupt_tables,
        repaired_tables,
        clean_after: !owed && refused_trees.is_empty() && refused_tables.is_empty(),
        refused_trees,
        refused_tables,
        scoped,
        checkpoint_used: sources.checkpoint.map(|(dir, _)| dir),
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
