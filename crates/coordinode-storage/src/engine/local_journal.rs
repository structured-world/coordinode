//! The member-local journal: this member's own recovery records (index use
//! guards and marks, the consensus vote and log bounds) on a store whose log
//! is a consensus log, which must never carry them. A record becomes durable
//! with one append to this journal, not with a flush of the tree that holds
//! it; the trees take it at once, under a coverage marker of this journal's
//! own index space, and the journal is replayed on open like the store's.
//!
//! A tree's table never holds the effect of a local entry the journal could
//! still lose: every flush syncs this journal first. A crash therefore loses
//! whole entries from the end of the journal and never leaves a tree covering
//! an index the journal no longer has unless that index is behind a purge.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use coordinode_core::namespace::NamespaceId;
use coordinode_core::txn::write_concern::Journal;
use lsm_tree::AnyTree;

use crate::engine::core::{LocalSync, LocalWrite};
use crate::engine::coverage::{self, Coverage, Domain, TreeCoverage};
use crate::engine::installation::Installations;
use crate::engine::open_sets::SetTrees;
use crate::engine::oplog_journal::{
    EmbeddedOplog, OplogJournalConfig, apply_oplog_ops_at, op_partition, sync_journal,
};
use crate::engine::partition::Partition;
use crate::engine::scope::{Scope, TreeId};
use crate::error::{StorageError, StorageResult};
use crate::oplog::entry::{OplogEntry, OplogOp};
use crate::placement::partition_wire_tag;

/// What [`AFTER_LISTING`] runs.
#[cfg(test)]
type ListingHook = Box<dyn FnOnce()>;

#[cfg(test)]
std::thread_local! {
    /// Runs once on this thread right after a compaction listed its trees,
    /// before it folds them: what a namespace created and written in that
    /// moment leaves.
    pub(crate) static AFTER_LISTING: core::cell::RefCell<Option<ListingHook>> =
        const { core::cell::RefCell::new(None) };
}

/// Run this thread's [`AFTER_LISTING`] hook, if one is set.
#[cfg(test)]
fn run_after_listing() {
    let hook = AFTER_LISTING.with(|hook| hook.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// How many compaction intervals of entries a journal holds before a deferred
/// record compacts it itself: far enough that a member writing synced records
/// (a log purge after each snapshot, a vote) never gets there.
const OVERDUE_INTERVALS: u64 = 16;

/// Whether the journal is due a compaction after an append.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Compaction {
    /// Fewer entries than a compaction interval since the last one.
    NotDue,
    /// An interval of entries has gathered: the next writer that waits on a
    /// sync anyway compacts.
    Due,
    /// [`OVERDUE_INTERVALS`] intervals have gathered: any writer compacts, so
    /// the journal stays bounded.
    Overdue,
}

/// See the module docs.
pub(crate) struct LocalJournal {
    log: Arc<Mutex<EmbeddedOplog>>,
    coverage: Coverage,
    dir: PathBuf,
    /// Entries appended since the last compaction.
    since_compaction: AtomicU64,
    /// Local entries between compactions: a compaction folds the base of
    /// every tree holding local records, flushes those trees and drops the
    /// covered segments. Most local records are few (an election, an index
    /// first used); the commit point is the frequent one, recorded once per
    /// synced group of the consensus log, and the default bounds the journal
    /// it grows without the flushes becoming a cost of their own.
    compact_every: u64,
}

impl LocalJournal {
    /// Where the journal of a store whose primary endpoint is `endpoint`
    /// lives: beside the consensus log, never inside its directory.
    pub(crate) fn dir(endpoint: &Path) -> PathBuf {
        endpoint.join("local-journal").join("0")
    }

    /// Open the journal in `dir` and replay into `targets` (the system set
    /// and every namespace's) every entry they do not cover.
    ///
    /// # Errors
    ///
    /// The journal cannot be read, a tree that holds local records lacks an
    /// index the journal no longer holds ([`StorageError::CoverageUnprovable`]),
    /// an entry records a namespace's tree without naming its namespace, or a
    /// replay write fails.
    pub(crate) fn open(
        dir: &Path,
        cfg: &OplogJournalConfig,
        targets: Targets<'_>,
        footprints: crate::engine::footprint::Footprints,
    ) -> StorageResult<Self> {
        // No durable ceiling: local records do not bound a read view.
        let mut log = EmbeddedOplog::open(dir, 0, cfg, None, footprints)?;
        let entries = log.read_all()?;
        let mut covered: HashMap<TreeId, TreeCoverage> = HashMap::new();
        for (id, tree) in targets.iter() {
            covered.insert(id, TreeCoverage::read(tree, Domain::Local)?);
        }
        // A purge first gives every tree that took an entry a durable base
        // (see `compact`), so a tree with no local record took none of the
        // purged prefix (the hole from index 0) and has nothing to prove
        // there. A hole above it is a loss, not a purge: every tree must
        // cover it.
        let excused = |id: TreeId, hole_start: u64| {
            hole_start == 0 && covered.get(&id).is_none_or(|c| !holds_local_records(c))
        };
        if !holes_covered(&entries, log.next_index(), &covered, excused) {
            return Err(StorageError::CoverageUnprovable {
                path: dir.display().to_string(),
                entries: entries.len(),
            });
        }
        // An index a tree covers is never handed out again, even when the
        // entry that held it was purged.
        log.advance_next_index(
            covered
                .values()
                .map(TreeCoverage::next_uncovered)
                .max()
                .unwrap_or(0),
        );
        let coverage = Coverage::new(log.next_index());
        // Every tree that holds local records is folded and flushed by the
        // next compaction, so its base keeps up with the purge.
        for (&id, c) in &covered {
            if let Some((base, _)) = c.base() {
                coverage.note_based(id, base);
            }
            if let Some(last) = c.marked_indices().last() {
                coverage.note_touched(id, last);
            }
        }
        for entry in &entries {
            for (id, ops) in &targets.group_ops(&entry.ops, entry.index)? {
                if covered.get(id).is_some_and(|c| c.contains(entry.index, 0)) {
                    continue;
                }
                let (tree, installations) = targets.tree(*id)?;
                coverage.note_touched(*id, entry.index);
                apply_oplog_ops_at(
                    id.part,
                    tree,
                    installations,
                    ops,
                    entry.ts,
                    entry.index,
                    Domain::Local,
                )?;
            }
        }
        if !entries.is_empty() {
            tracing::info!(dir = %dir.display(), entries = entries.len(), "local journal replayed");
        }
        Ok(Self {
            log: Arc::new(Mutex::new(log)),
            coverage,
            dir: dir.to_path_buf(),
            since_compaction: AtomicU64::new(0),
            compact_every: cfg.local_journal_compact_entries,
        })
    }

    /// The journal itself: the flushes that must sync it first, and its
    /// flusher.
    pub(crate) fn log(&self) -> &Arc<Mutex<EmbeddedOplog>> {
        &self.log
    }

    /// Journal `writes` and apply them to `into`'s trees at `seqno`, durable
    /// before returning under [`LocalSync::BeforeUse`]; `fold_seqno` hands
    /// out a seqno above every one applied so far, for a fold. Returns
    /// whether a compaction is due, and how urgently.
    ///
    /// # Errors
    ///
    /// The append or its sync fails, or a write names a missing partition.
    pub(crate) fn commit(
        &self,
        into: Targets<'_>,
        namespace: Option<NamespaceId>,
        writes: Vec<LocalWrite>,
        sync: LocalSync,
        seqno: u64,
        fold_seqno: impl Fn() -> u64,
    ) -> StorageResult<Compaction> {
        let ops = entry_ops(namespace, writes)?;
        let bytes = ops.iter().map(op_bytes).sum();
        let level = match sync {
            LocalSync::BeforeUse => Journal::Journal,
            LocalSync::Deferred => Journal::Cache,
        };
        // The append takes the ops and the apply after it needs them: an
        // apply before the append could reach a table ahead of its entry.
        // Local records are a few keys, so the copy is small.
        let applied = ops.clone();
        let index = self
            .log
            .lock()
            .map_err(|_| StorageError::Io("local journal mutex poisoned".into()))?
            .append_ops(ops, seqno, level, bytes)?;
        for (id, ops) in &into.group_ops(&applied, index)? {
            let (tree, installations) = into.tree(*id)?;
            self.coverage.note_touched(*id, index);
            apply_oplog_ops_at(
                id.part,
                tree,
                installations,
                ops,
                seqno,
                index,
                Domain::Local,
            )?;
        }
        // An intermediate fold of the trees at hand; the journal is shortened
        // only by a compaction, which folds every tree first.
        if self.coverage.mark_applied(index)
            && let Some(mut folded) = self.coverage.try_lock_folded()
        {
            self.fold(
                into.iter(),
                self.coverage.applied_prefix(),
                &mut folded,
                fold_seqno(),
            );
        }
        // Counts entries, far below u64::MAX.
        let since = self.since_compaction.fetch_add(1, Ordering::Relaxed) + 1;
        // An interval so large that the multiple overflows is never overdue.
        let overdue = self.compact_every.checked_mul(OVERDUE_INTERVALS);
        Ok(if overdue.is_some_and(|overdue| since >= overdue) {
            Compaction::Overdue
        } else if since >= self.compact_every {
            Compaction::Due
        } else {
            Compaction::NotDue
        })
    }

    /// Fold the applied prefix into the base of every tree that holds local
    /// records; returns the base now written to all of them. `at` exceeds the
    /// seqno of every marker below it.
    fn fold<'t>(
        &self,
        trees: impl IntoIterator<Item = (TreeId, &'t AnyTree)>,
        next: u64,
        folded: &mut coverage::FoldGuard<'_>,
        at: u64,
    ) -> u64 {
        for (id, tree) in trees {
            let based = self.coverage.based(id);
            if !self.holds_records(id) || based >= next {
                continue;
            }
            coverage::write_fold(tree, Domain::Local, based, next, &[], at);
            self.coverage.note_based(id, next);
        }
        folded.set_folded(next);
        next
    }

    /// Whether tree `id` took a local entry, now or before this open.
    fn holds_records(&self, id: TreeId) -> bool {
        self.coverage.based(id) > 0 || self.coverage.touched_since(id, 0)
    }

    /// Fold the base of every tree that holds local records, flush those
    /// trees through `flush`, and drop the segments they now cover durably.
    /// `trees` lists every tree open now, of every namespace: an entry is
    /// dropped only once each tree it reached covers it, and a tree no
    /// longer open is a dropped namespace's, whose entries nothing needs.
    ///
    /// # Errors
    ///
    /// A flush, the seal of the active segment or a removal fails.
    pub(crate) fn compact(
        &self,
        trees: impl FnOnce() -> Vec<(TreeId, AnyTree)>,
        at: u64,
        flush: impl Fn(&AnyTree) -> StorageResult<()>,
    ) -> StorageResult<()> {
        let below = {
            let mut folded = self.coverage.lock_folded();
            // The bound is taken before the trees are listed: an entry below
            // it was applied before, into a tree whose set was open by then,
            // so the list holds it. A namespace opened after the listing
            // takes only entries at or above the bound, which stay.
            let next = self.coverage.applied_prefix();
            let trees = trees();
            #[cfg(test)]
            run_after_listing();
            self.fold(
                trees.iter().map(|(id, tree)| (*id, tree)),
                next,
                &mut folded,
                at,
            );
            for (id, tree) in &trees {
                if self.holds_records(*id) {
                    flush(tree)?;
                }
            }
            next
        };
        let mut log = self
            .log
            .lock()
            .map_err(|_| StorageError::Io("local journal mutex poisoned".into()))?;
        log.rotate()?;
        let removed = log.purge_before(below)?;
        drop(log);
        self.since_compaction.store(0, Ordering::Relaxed);
        tracing::debug!(dir = %self.dir.display(), removed, below, "local journal compacted");
        Ok(())
    }

    /// Remove the journal's directory once [`Self::compact`] left every
    /// entry covered durably by the trees. The trees keep their coverage, so
    /// a journal opened here later hands out indices above it. What its files
    /// were charged goes back to `footprints`.
    ///
    /// # Errors
    ///
    /// The directory cannot be removed.
    pub(crate) fn retire(
        self,
        footprints: &crate::engine::footprint::Footprints,
    ) -> StorageResult<()> {
        let Self { log, dir, .. } = self;
        drop(log);
        std::fs::remove_dir_all(&dir)
            .map_err(|e| StorageError::Io(format!("remove local journal {dir:?}: {e}")))?;
        footprints.removed_tree(&dir);
        Ok(())
    }

    /// Make every local record appended so far durable.
    ///
    /// # Errors
    ///
    /// The sync fails, now or earlier.
    pub(crate) fn sync(&self) -> StorageResult<()> {
        sync_journal(&self.log)
    }
}

/// Whether a tree carries any local coverage: a base or a marker.
fn holds_local_records(coverage: &TreeCoverage) -> bool {
    coverage.has_record() || coverage.marked_indices().next().is_some()
}

/// The ops of an entry recording `writes`: the deployment's records first,
/// then, after the marker naming `namespace`, the records of its trees, so
/// the replay finds each record's tree from the entry alone.
///
/// # Errors
///
/// A record of a namespace's tree without `namespace`.
fn entry_ops(
    namespace: Option<NamespaceId>,
    writes: Vec<LocalWrite>,
) -> StorageResult<Vec<OplogOp>> {
    let (deployment, scoped): (Vec<LocalWrite>, Vec<LocalWrite>) = writes
        .into_iter()
        .partition(|write| write_partition(write).is_deployment());
    let mut ops: Vec<OplogOp> = deployment.into_iter().map(into_op).collect();
    if let Some(first) = scoped.first() {
        let Some(namespace) = namespace else {
            return Err(StorageError::InvalidConfig(format!(
                "a record of the {} partition names no namespace",
                write_partition(first).name()
            )));
        };
        ops.reserve(scoped.len() + 1);
        ops.push(OplogOp::Namespace {
            id: namespace.as_raw(),
        });
        ops.extend(scoped.into_iter().map(into_op));
    }
    Ok(ops)
}

/// The partition `write` records into.
fn write_partition(write: &LocalWrite) -> Partition {
    match write {
        LocalWrite::Put { partition, .. } | LocalWrite::Delete { partition, .. } => *partition,
    }
}

fn into_op(write: LocalWrite) -> OplogOp {
    match write {
        LocalWrite::Put {
            partition,
            key,
            value,
        } => OplogOp::Insert {
            partition: partition_wire_tag(partition),
            key,
            value,
        },
        LocalWrite::Delete { partition, key } => OplogOp::Delete {
            partition: partition_wire_tag(partition),
            key,
        },
    }
}

/// What local entries are applied to: sets of trees, each with its index
/// tree's installations. Every tree is addressed by its set and partition,
/// never by the partition alone: one partition has a tree in every
/// namespace.
#[derive(Clone, Copy)]
pub(crate) struct Targets<'a> {
    sets: &'a [&'a SetTrees],
}

/// The trees of an entry's records, each with the records it takes, in
/// tree order.
type Grouped<'o> = std::collections::BTreeMap<TreeId, Vec<&'o OplogOp>>;

impl<'a> Targets<'a> {
    /// The trees of `sets`.
    pub(crate) fn new(sets: &'a [&'a SetTrees]) -> Self {
        Self { sets }
    }

    /// Every tree of every set.
    fn iter(&self) -> impl Iterator<Item = (TreeId, &'a AnyTree)> + 'a {
        self.sets.iter().flat_map(|set| set.iter())
    }

    /// The set of `scope`, when it is one of these.
    fn set(&self, scope: Scope) -> Option<&'a SetTrees> {
        self.sets.iter().copied().find(|set| set.scope() == scope)
    }

    /// Tree `id`, with its installations when it is an index tree.
    ///
    /// # Errors
    ///
    /// [`StorageError::PartitionNotFound`] when it is not one of these.
    fn tree(&self, id: TreeId) -> StorageResult<(&'a AnyTree, Option<&'a Installations>)> {
        let set = self.set(id.scope);
        let tree = set
            .and_then(|set| set.get(id.part))
            .ok_or_else(|| StorageError::PartitionNotFound { name: id.name() })?;
        Ok((tree, set.and_then(|set| set.installations_of(id.part))))
    }

    /// The ops of the entry at `index` by the tree each lands in. A record of
    /// the deployment lands in the system set; a record of a namespace's tree
    /// in that of the namespace the last marker before it names, and nowhere
    /// when that namespace's set is not one of these (dropped since).
    ///
    /// # Errors
    ///
    /// A namespace's record no marker names: its tree is not known, and it is
    /// neither guessed nor left out.
    fn group_ops<'o>(&self, ops: &'o [OplogOp], index: u64) -> StorageResult<Grouped<'o>> {
        let mut grouped = Grouped::new();
        // The namespace the records after the last marker belong to;
        // `Some(None)` for one whose set is not here.
        let mut namespace: Option<Option<NamespaceId>> = None;
        for op in ops {
            if let OplogOp::Namespace { id } = op {
                let id = NamespaceId::from_raw(*id);
                namespace = Some(self.set(Scope::Namespace(id)).map(|_| id));
                continue;
            }
            let Some(part) = op_partition(op) else {
                continue;
            };
            let id = if part.is_deployment() {
                TreeId::system(part)
            } else {
                match namespace {
                    Some(Some(namespace)) => TreeId::namespace(namespace, part),
                    Some(None) => continue,
                    None => {
                        return Err(StorageError::Io(format!(
                            "local journal entry {index} records the {} partition without \
                             naming its namespace",
                            part.name()
                        )));
                    }
                }
            };
            grouped.entry(id).or_default().push(op);
        }
        Ok(grouped)
    }
}

/// `part`'s tree in `trees`.
///
/// # Errors
///
/// [`StorageError::PartitionNotFound`] when it is not there.
pub(crate) fn tree_of(
    trees: &HashMap<Partition, AnyTree>,
    part: Partition,
) -> StorageResult<&AnyTree> {
    trees
        .get(&part)
        .ok_or_else(|| StorageError::PartitionNotFound {
            name: part.name().to_string(),
        })
}

/// The bytes an op carries, for the journal's unsynced-tail accounting.
fn op_bytes(op: &OplogOp) -> u64 {
    match op {
        OplogOp::Insert { key, value, .. } => (key.len() + value.len()) as u64,
        OplogOp::Delete { key, .. } => key.len() as u64,
        _ => 0,
    }
}

/// Whether every index below `next` that `entries` lack (a purged prefix, a
/// segment lost from the middle) is covered by each tree in `covered`, except
/// where `skip(tree, hole_start)` excuses the tree from that hole. A tree
/// without coverage for such an index would never be replayed the entry it
/// may have missed.
pub(crate) fn holes_covered<K: Copy + Eq + std::hash::Hash>(
    entries: &[OplogEntry],
    next: u64,
    covered: &HashMap<K, TreeCoverage>,
    skip: impl Fn(K, u64) -> bool,
) -> bool {
    let mut holes: Vec<(u64, u64)> = Vec::new();
    let mut expected = 0u64;
    for entry in entries {
        if entry.index > expected {
            holes.push((expected, entry.index));
        }
        // Indices are far below u64::MAX: one per commit.
        expected = expected.max(entry.index + 1);
    }
    if next > expected {
        holes.push((expected, next));
    }
    covered.iter().all(|(&part, c)| {
        let base = c.base().map_or(0, |(base, _)| base);
        holes.iter().all(|&(start, end)| {
            skip(part, start) || (start.max(base)..end).all(|i| c.contains(i, 0))
        })
    })
}
