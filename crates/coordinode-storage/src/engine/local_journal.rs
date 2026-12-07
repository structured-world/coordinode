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

/// A node-local record in the system Raft tree: the first journal index whose
/// entries name the namespace of every record of a namespace's tree, as a
/// big-endian `u64`. Absent from a journal written before entries did.
pub(crate) const ADDRESSED_FROM_KEY: &[u8] = b"local:journal-addressed-from";

/// The first addressed index [`ADDRESSED_FROM_KEY`] records in `targets`'
/// system Raft tree, if any.
///
/// # Errors
///
/// The read fails, or the record does not decode.
fn addressed_from(targets: &Targets<'_>) -> StorageResult<Option<u64>> {
    use lsm_tree::AbstractTree as _;
    let (raft, _) = targets.tree(TreeId::system(Partition::Raft))?;
    let Some(bytes) = raft.get(ADDRESSED_FROM_KEY, lsm_tree::SeqNo::MAX)? else {
        return Ok(None);
    };
    let payload = crate::engine::revision::payload_of(&bytes)?;
    let raw: [u8; 8] = payload.try_into().map_err(|_| {
        StorageError::Serialization(
            "the local journal's first addressed index does not decode".into(),
        )
    })?;
    Ok(Some(u64::from_be_bytes(raw)))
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
    /// and every namespace's) every entry they do not cover; `next_seqno`
    /// hands out a seqno above every one applied so far.
    ///
    /// A journal whose entries did not name their records' namespaces yet
    /// ([`ADDRESSED_FROM_KEY`] absent) has its records of namespace trees left
    /// out where the replay meets them, since their tree is not known; when
    /// such a record may exist, in the journal or folded into a tree already,
    /// every namespace's index copies are durably taken as unknown here
    /// ([`INDEX_TRANSFER_KEY`](crate::engine::index_copies::INDEX_TRANSFER_KEY)
    /// without an inventory), so none answers as checked before the index
    /// layer checks it. Only then is the record of the first addressed entry
    /// written: a crash in between finds the journal as it was and protects
    /// again.
    ///
    /// # Errors
    ///
    /// The journal cannot be read, a tree that holds local records lacks an
    /// index the journal no longer holds ([`StorageError::CoverageUnprovable`]),
    /// an entry past the addressed ones records a namespace's tree without
    /// naming its namespace, or a replay or protection write fails.
    pub(crate) fn open(
        dir: &Path,
        cfg: &OplogJournalConfig,
        targets: Targets<'_>,
        footprints: crate::engine::footprint::Footprints,
        next_seqno: &dyn Fn() -> u64,
    ) -> StorageResult<Self> {
        // Its own ceiling, never read: local records do not bound a read view.
        let mut log =
            EmbeddedOplog::open(dir, 0, cfg, Arc::new(AtomicU64::new(u64::MAX)), footprints)?;
        let entries = log.read_all()?;
        let mut covered: HashMap<TreeId, TreeCoverage> = HashMap::new();
        for (id, tree) in targets.iter() {
            covered.insert(id, TreeCoverage::read(tree, Domain::Local)?);
        }
        // A purge first gives every tree that took an entry a durable base
        // (see `compact`), so a tree with no local record took none of the
        // purged prefix (the hole from index 0) and has nothing to prove
        // there. A hole above it is a loss, not a purge: every tree must
        // cover it. The system set's trees are checked now, the namespaces'
        // once the first addressed index is read (below).
        let holes = journal_holes(&entries, log.next_index());
        let unprovable = || StorageError::CoverageUnprovable {
            path: dir.display().to_string(),
            entries: entries.len(),
        };
        if !trees_cover(&holes, &covered, |id| id.scope == Scope::System, 0) {
            return Err(unprovable());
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
        // The system set's trees first: the record of the first addressed
        // entry is one of their records, and may be in the journal alone.
        let replay = |scope_is_system: bool, addressed_from: u64| -> StorageResult<()> {
            for entry in &entries {
                for (id, ops) in &targets.group(entry, addressed_from)? {
                    if (id.scope == Scope::System) != scope_is_system
                        || covered.get(id).is_some_and(|c| c.contains(entry.index, 0))
                    {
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
            Ok(())
        };
        replay(true, u64::MAX)?;
        let addressed = addressed_from(&targets)?;
        // Below the addressed entries (all of them while none is), a
        // namespace tree's coverage proves nothing: a purge then folded only
        // the trees of the namespace that wrote last, by partition, so another
        // namespace's tree can lack indices the journal no longer holds. What
        // that range left unproved, the protection taken when the journal was
        // first addressed covers.
        if !trees_cover(
            &holes,
            &covered,
            |id| id.scope != Scope::System,
            addressed.unwrap_or(u64::MAX),
        ) {
            return Err(unprovable());
        }
        // Below the addressed entries, a record of a namespace's tree no
        // marker names is left out.
        replay(false, addressed.unwrap_or(u64::MAX))?;
        if !entries.is_empty() {
            tracing::info!(dir = %dir.display(), entries = entries.len(), "local journal replayed");
        }
        // A record of a namespace's tree written before entries named their
        // namespace may still be in the journal, or folded into a tree
        // already, where an earlier fold could also have removed one a tree
        // of the same partition in another namespace still lacked: an empty
        // tail proves nothing then, only a namespace tree that never took a
        // local record does.
        let unaddressed = addressed.is_none()
            && (entries.iter().any(|entry| records_unaddressed(&entry.ops))
                || covered
                    .iter()
                    .any(|(id, c)| id.scope != Scope::System && holds_local_records(c)));
        let journal = Self {
            log: Arc::new(Mutex::new(log)),
            coverage,
            dir: dir.to_path_buf(),
            since_compaction: AtomicU64::new(0),
            compact_every: cfg.local_journal_compact_entries,
        };
        if addressed.is_none() {
            journal.address(targets, unaddressed, next_seqno)?;
        }
        Ok(journal)
    }

    /// Record that entries from the next index on name their records'
    /// namespaces; first, when `unaddressed` records may exist, take every
    /// namespace's index copies as unknown, durably, one entry per namespace.
    fn address(
        &self,
        targets: Targets<'_>,
        unaddressed: bool,
        next_seqno: &dyn Fn() -> u64,
    ) -> StorageResult<()> {
        let from = self
            .log
            .lock()
            .map_err(|_| StorageError::Io("local journal mutex poisoned".into()))?
            .next_index();
        if unaddressed {
            let namespaces: Vec<NamespaceId> = targets.namespaces().collect();
            tracing::warn!(
                namespaces = namespaces.len(),
                "the member-local journal holds index records that name no namespace; every \
                 index copy answers from the records until it is checked here"
            );
            for namespace in namespaces {
                self.commit(
                    targets,
                    Some(namespace),
                    vec![LocalWrite::Put {
                        partition: Partition::Schema,
                        key: crate::engine::index_copies::INDEX_TRANSFER_KEY.to_vec(),
                        value: Vec::new(),
                    }],
                    LocalSync::BeforeUse,
                    next_seqno(),
                    next_seqno,
                )?;
            }
        }
        self.commit(
            targets,
            None,
            vec![LocalWrite::Put {
                partition: Partition::Raft,
                key: ADDRESSED_FROM_KEY.to_vec(),
                value: from.to_be_bytes().to_vec(),
            }],
            LocalSync::BeforeUse,
            next_seqno(),
            next_seqno,
        )?;
        Ok(())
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
        // Every entry written here names its records' namespaces.
        for (id, ops) in &into.group_ops(&applied, index, 0)? {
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
            self.fold(into.iter(), &mut folded, fold_seqno());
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
        folded: &mut coverage::FoldGuard<'_>,
        at: u64,
    ) -> u64 {
        let next = self.coverage.applied_prefix();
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
    /// `trees` is every tree open now, of every namespace: an entry is
    /// dropped only once each tree it reached covers it, and a tree no
    /// longer open is a dropped namespace's, whose entries nothing needs.
    ///
    /// # Errors
    ///
    /// A flush, the seal of the active segment or a removal fails.
    pub(crate) fn compact(
        &self,
        trees: &[(TreeId, AnyTree)],
        at: u64,
        flush: impl Fn(&AnyTree) -> StorageResult<()>,
    ) -> StorageResult<()> {
        let below = {
            let mut folded = self.coverage.lock_folded();
            let next = self.fold(trees.iter().map(|(id, tree)| (*id, tree)), &mut folded, at);
            for (id, tree) in trees {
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
    /// a journal opened here later hands out indices above it.
    ///
    /// # Errors
    ///
    /// The directory cannot be removed.
    pub(crate) fn retire(self) -> StorageResult<()> {
        let Self { log, dir, .. } = self;
        drop(log);
        std::fs::remove_dir_all(&dir)
            .map_err(|e| StorageError::Io(format!("remove local journal {dir:?}: {e}")))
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

    /// The namespaces whose sets these are.
    fn namespaces(&self) -> impl Iterator<Item = NamespaceId> + 'a {
        self.sets.iter().filter_map(|set| match set.scope() {
            Scope::Namespace(namespace) => Some(namespace),
            Scope::System => None,
        })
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

    /// The ops of `entry` by the tree each lands in; see [`Self::group_ops`].
    fn group<'o>(&self, entry: &'o OplogEntry, addressed_from: u64) -> StorageResult<Grouped<'o>> {
        self.group_ops(&entry.ops, entry.index, addressed_from)
    }

    /// The ops of the entry at `index` by the tree each lands in. A record of
    /// the deployment lands in the system set; a record of a namespace's tree
    /// in that of the namespace the last marker before it names, and nowhere
    /// when that namespace's set is not one of these (dropped since). A
    /// namespace's record no marker names, in an entry below
    /// `addressed_from`, was written before entries named it: its tree is not
    /// known, and it is left out (the open protected what it could have
    /// protected instead).
    ///
    /// # Errors
    ///
    /// A namespace's record no marker names in an entry at or above
    /// `addressed_from`.
    fn group_ops<'o>(
        &self,
        ops: &'o [OplogOp],
        index: u64,
        addressed_from: u64,
    ) -> StorageResult<Grouped<'o>> {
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
                    None if index < addressed_from => continue,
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

/// Whether `ops` record a namespace's tree without a marker naming it: an
/// entry written before entries named it.
fn records_unaddressed(ops: &[OplogOp]) -> bool {
    for op in ops {
        if matches!(op, OplogOp::Namespace { .. }) {
            return false;
        }
        if op_partition(op).is_some_and(|part| !part.is_deployment()) {
            return true;
        }
    }
    false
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
    let holes = journal_holes(entries, next);
    covered.iter().all(|(&part, c)| {
        holes
            .iter()
            .all(|&(start, end)| skip(part, start) || covers(c, start, end))
    })
}

/// The ranges of indices below `next` that `entries` lack: a purged prefix,
/// a segment lost from the middle.
fn journal_holes(entries: &[OplogEntry], next: u64) -> Vec<(u64, u64)> {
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
    holes
}

/// Whether `c` covers every index in `start..end`.
fn covers(c: &TreeCoverage, start: u64, end: u64) -> bool {
    let base = c.base().map_or(0, |(base, _)| base);
    (start.max(base)..end).all(|i| c.contains(i, 0))
}

/// Whether each tree of `covered` that `checked` selects covers the part of
/// every hole at or above `floor`; a tree with no local record is excused
/// from a hole starting at index 0, the purged prefix it took nothing of.
fn trees_cover(
    holes: &[(u64, u64)],
    covered: &HashMap<TreeId, TreeCoverage>,
    checked: impl Fn(TreeId) -> bool,
    floor: u64,
) -> bool {
    covered
        .iter()
        .filter(|(id, _)| checked(**id))
        .all(|(_, c)| {
            holes.iter().all(|&(start, end)| {
                let start = start.max(floor);
                start >= end || (start == 0 && !holds_local_records(c)) || covers(c, start, end)
            })
        })
}
