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

use core::ops::Range;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use coordinode_core::namespace::NamespaceId;
use coordinode_core::txn::write_concern::Journal;
use lsm_tree::{AbstractTree as _, AnyTree};

use crate::engine::core::{LocalSync, LocalWrite};
use crate::engine::coverage::{self, Coverage, Domain, TreeCoverage};
use crate::engine::index_copies::INDEX_TRANSFER_KEY;
use crate::engine::installation::Installations;
use crate::engine::open_sets::SetTrees;
use crate::engine::oplog_journal::{
    EmbeddedOplog, OplogJournalConfig, apply_oplog_ops_at, op_partition, sync_journal,
};
use crate::engine::partition::Partition;
use crate::engine::revision;
use crate::engine::scope::{Scope, TreeId};
use crate::error::{StorageError, StorageResult};
use crate::oplog::entry::{OplogEntry, OplogOp};
use crate::oplog::manager::FoundLog;
use crate::placement::partition_wire_tag;

/// What [`AFTER_LISTING`], [`AFTER_APPEND`] and [`ON_APPEND_WAIT`] run.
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

#[cfg(test)]
std::thread_local! {
    /// Runs once on this thread between the append of a local entry and its
    /// apply: the moment a cut must wait out.
    pub(crate) static AFTER_APPEND: core::cell::RefCell<Option<ListingHook>> =
        const { core::cell::RefCell::new(None) };
}

/// Run this thread's [`AFTER_APPEND`] hook, if one is set.
#[cfg(test)]
fn run_after_append() {
    let hook = AFTER_APPEND.with(|hook| hook.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

#[cfg(test)]
std::thread_local! {
    /// Runs once when this thread's append finds the journal held by another:
    /// it waits there next.
    pub(crate) static ON_APPEND_WAIT: core::cell::RefCell<Option<ListingHook>> =
        const { core::cell::RefCell::new(None) };
}

/// Run this thread's [`ON_APPEND_WAIT`] hook, if one is set and `log` is held.
#[cfg(test)]
fn run_on_append_wait(log: &Mutex<EmbeddedOplog>) {
    if !matches!(log.try_lock(), Err(std::sync::TryLockError::WouldBlock)) {
        return;
    }
    let hook = ON_APPEND_WAIT.with(|hook| hook.borrow_mut().take());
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

/// The tree whose local base records what every tree holds: the member's own
/// consensus tree, which no other member's copy ever replaces.
pub(crate) const RECORDING: TreeId = TreeId::system(Partition::Raft);

/// The base of a copy's recording tree and the removal of the markers it
/// stands for.
pub(crate) type CopiedBound = (lsm_tree::PinnedEntry, lsm_tree::PinnedRangeTombstone);

/// What the recording tree of a copy holds in place of the journal the copy
/// lacks: every tree of it holds each local entry below `next`. Written at
/// `seqno`, which exceeds every seqno the copied tree holds. `None` when no
/// entry lies below `next`.
pub(crate) fn copied_bound(next: u64, seqno: lsm_tree::SeqNo) -> Option<CopiedBound> {
    (next > 0).then(|| {
        (
            lsm_tree::PinnedEntry {
                key: Domain::Local.base_key().into(),
                value: coverage::encode_base(next, &next.to_be_bytes()).into(),
                seqno,
                value_type: lsm_tree::ValueType::Value,
            },
            lsm_tree::PinnedRangeTombstone {
                start: Domain::Local.marker_key(0, 0).into(),
                end: Domain::Local.marker_key(next, 0).into(),
                seqno,
            },
        )
    })
}

/// The index below which every tree holds in its tables each entry it took,
/// from `base`, the recording tree's own base and its payload: what the last
/// purge recorded before it dropped a segment. 0, which proves nothing, where
/// none recorded one. The store's own journal keeps its bound the same way,
/// in the deployment's records tree ([`crate::engine::closed_sets`]).
///
/// # Errors
///
/// The payload is not a bound, or one past the base it lies in.
pub(crate) fn recorded_bound(base: Option<(u64, &[u8])>) -> StorageResult<u64> {
    let Some((base, payload)) = base.filter(|(_, payload)| !payload.is_empty()) else {
        return Ok(0);
    };
    let bound = <[u8; 8]>::try_from(payload)
        .map(u64::from_be_bytes)
        .map_err(|_| {
            StorageError::Serialization(format!(
                "the bound every tree holds the entries below is {} bytes, expected 8",
                payload.len()
            ))
        })?;
    if bound > base {
        return Err(StorageError::Serialization(format!(
            "every tree is said to hold the entries below {bound}, past the base \
             {base} it is recorded in"
        )));
    }
    Ok(bound)
}

/// What a store's trees say of its member-local journal, once they prove
/// that no entry it lost is missing from any of them.
pub(crate) struct Proven {
    covered: HashMap<TreeId, TreeCoverage>,
    /// The bound the recording tree's base carries ([`recorded_bound`]).
    held_below: u64,
    /// One past the last index the journal or a tree records.
    next: u64,
    /// [`lost_with_own_tree`], in a store bound to a group.
    beginning_lost: bool,
}

/// Whether the beginning of the journal `found` is gone together with the
/// member's own tree ([`RECORDING`]), the one record of what a purge dropped:
/// that tree accounts for no entry before the first one left, although a
/// member's first records are its own. With no entry left and none recorded
/// by any tree, the member's tree must hold no record at all. An entry the
/// journal's own files name as lost is no beginning: that loss stands.
fn lost_with_own_tree(
    targets: Targets<'_>,
    found: &FoundLog,
    covered: &HashMap<TreeId, TreeCoverage>,
) -> StorageResult<bool> {
    let Some(own) = covered.get(&RECORDING) else {
        return Ok(false);
    };
    let lost_below = match found.entries().first() {
        Some(first) if first.index == 0 => return Ok(false),
        Some(first) => first.index,
        None if found.end() > 0 => return Ok(false),
        None => covered
            .values()
            .map(TreeCoverage::next_uncovered)
            .fold(0, u64::max),
    };
    if own.has_record() || own.marked_indices().any(|index| index < lost_below) {
        return Ok(false);
    }
    if lost_below > 0 {
        return Ok(true);
    }
    let (tree, _) = targets.tree(RECORDING)?;
    Ok(tree
        .range(coverage::USER_KEYSPACE_START.., lsm_tree::SeqNo::MAX, None)
        .next()
        .is_none())
}

/// Whether what tree `id` may have lost with the beginning of the journal is
/// made good without the lost entries: the consensus records by their second
/// copy, the index marks of a namespace's Schema tree by checking every copy
/// again ([`LocalJournal::exclude_index_copies`]). Any other tree is let
/// through only while nothing says it ever took a local record.
fn made_good(id: TreeId, covered: Option<&TreeCoverage>) -> bool {
    id == RECORDING
        || (id.part == Partition::Schema && matches!(id.scope, Scope::Namespace(_)))
        || covered.is_none_or(|c| c.next_uncovered() == 0)
}

impl Proven {
    /// Prove by the coverage records of `targets` that they hold every entry
    /// the journal `found` no longer does, or, in a store `bound` says
    /// belongs to a group, that what they lack was lost with the member's
    /// own tree and is made good without it. Changes nothing.
    ///
    /// # Errors
    ///
    /// A tree lacks an index the journal no longer holds
    /// ([`StorageError::CoverageUnprovable`]), or a coverage record or the
    /// binding cannot be read.
    pub(crate) fn by(
        targets: Targets<'_>,
        found: &FoundLog,
        bound: impl FnOnce() -> StorageResult<bool>,
    ) -> StorageResult<Self> {
        let mut covered: HashMap<TreeId, TreeCoverage> = HashMap::new();
        for (id, tree) in targets.iter() {
            covered.insert(id, TreeCoverage::read(tree, Domain::Local)?);
        }
        // A hole from index 0 is a purge's only as far as a compaction
        // recorded that every tree held what it dropped; any other hole is a
        // loss, which each tree must cover by its own record. The recording
        // tree always covers its own.
        let held_below = recorded_bound(covered.get(&RECORDING).and_then(TreeCoverage::base))?;
        let beginning_lost = lost_with_own_tree(targets, found, &covered)? && bound()?;
        let excused = |id: TreeId, hole: &Range<u64>| {
            hole.start == 0
                && ((id != RECORDING && hole.end <= held_below)
                    || (beginning_lost && made_good(id, covered.get(&id))))
        };
        // No columnar table takes a member's own record.
        let next = refuse_uncovered(found, &covered, 0, excused)?;
        Ok(Self {
            covered,
            held_below,
            next,
            beginning_lost,
        })
    }
}

/// See the module docs.
pub(crate) struct LocalJournal {
    log: Arc<Mutex<EmbeddedOplog>>,
    coverage: Coverage,
    dir: PathBuf,
    /// The bound the recording tree's base carries ([`recorded_bound`]); read
    /// and changed under the fold lock only.
    held_below: AtomicU64,
    /// Set by an open that found the journal's beginning lost with the
    /// member's own tree, until a compaction records a bound again.
    beginning_lost: AtomicBool,
    /// Entries appended since the last compaction.
    since_compaction: AtomicU64,
    /// The count of [`Self::since_compaction`] a compaction put off waits for
    /// ([`Self::put_off_compaction`]); 0 while none is.
    put_off_until: AtomicU64,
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

    /// Open the journal `found` was read from and replay into `targets` (the
    /// system set and every namespace's) every entry they do not cover. A
    /// history they do not prove whole is refused before a file of the
    /// journal changes. `bound` is as for [`Proven::by`]; after an open that
    /// needed it ([`Self::beginning_lost`]) the caller makes good what was
    /// lost before anything reads the trees.
    ///
    /// # Errors
    ///
    /// As [`Proven::by`]; the journal cannot be opened, an entry records a
    /// namespace's tree without naming its namespace, or a replay write
    /// fails.
    pub(crate) fn open(
        found: FoundLog,
        cfg: &OplogJournalConfig,
        targets: Targets<'_>,
        footprints: crate::engine::footprint::Footprints,
        bound: impl FnOnce() -> StorageResult<bool>,
    ) -> StorageResult<Self> {
        let Proven {
            covered,
            held_below,
            next,
            beginning_lost,
        } = Proven::by(targets, &found, bound)?;
        let dir = found.dir().to_path_buf();
        // No durable ceiling: local records do not bound a read view.
        let (mut log, entries) = EmbeddedOplog::open_found(found, cfg, None, footprints)?;
        // An index a tree covers is never handed out again, even when the
        // entry that held it was purged.
        log.advance_next_index(next);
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
            dir,
            held_below: AtomicU64::new(held_below),
            beginning_lost: AtomicBool::new(beginning_lost),
            since_compaction: AtomicU64::new(0),
            put_off_until: AtomicU64::new(0),
            compact_every: cfg.local_journal_compact_entries,
        })
    }

    /// Whether this member's own records were lost with the beginning of the
    /// journal and no compaction has recorded a bound since: until one does,
    /// every open finds the loss again and makes it good again.
    pub(crate) fn beginning_lost(&self) -> bool {
        self.beginning_lost.load(Ordering::Acquire)
    }

    /// Take every index copy of every namespace of `into` as unknown: the
    /// lost beginning may have held a finding against one, or the guard of
    /// one in use, that no tree has. The marker is the one a transfer of the
    /// index partition leaves when its inventory is not known, so the index
    /// layer checks each copy before using it. One synced entry covers every
    /// namespace and follows the replay: an interruption leaves either all
    /// of them marked or the loss to be found again, and no entry left of the
    /// lost journal takes a mark back. A namespace the replay left with that
    /// very marker takes no other, so a member refused at every start writes
    /// it once; a marker that names an inventory is replaced.
    ///
    /// # Errors
    ///
    /// A marker cannot be read, the append or its sync fails, or a tree
    /// refuses the record.
    pub(crate) fn exclude_index_copies(
        &self,
        into: Targets<'_>,
        seqno: impl Fn() -> u64,
    ) -> StorageResult<()> {
        let mut ops = Vec::new();
        for set in into.sets {
            let Scope::Namespace(id) = set.scope() else {
                continue;
            };
            let schema =
                set.get(Partition::Schema)
                    .ok_or_else(|| StorageError::PartitionNotFound {
                        name: TreeId::namespace(id, Partition::Schema).name(),
                    })?;
            let stored = schema.get(INDEX_TRANSFER_KEY, lsm_tree::SeqNo::MAX)?;
            let marker = revision::user_bytes(Partition::Schema, INDEX_TRANSFER_KEY, stored)?;
            if marker.is_some_and(|inventory| inventory.is_empty()) {
                continue;
            }
            ops.push(OplogOp::Namespace { id: id.as_raw() });
            ops.push(OplogOp::Insert {
                partition: partition_wire_tag(Partition::Schema),
                key: INDEX_TRANSFER_KEY.to_vec(),
                value: Vec::new(),
            });
        }
        if ops.is_empty() {
            return Ok(());
        }
        self.commit_ops(into, ops, LocalSync::BeforeUse, &seqno, &seqno)?;
        Ok(())
    }

    /// The journal itself: the flushes that must sync it first, and its
    /// flusher.
    pub(crate) fn log(&self) -> &Arc<Mutex<EmbeddedOplog>> {
        &self.log
    }

    /// The directory its segments are in.
    pub(crate) fn segments(&self) -> &Path {
        &self.dir
    }

    /// Run `cut` while no local record is appended, handing it the index the
    /// next one takes: every tree holds each entry below it, and none at or
    /// above it. Waits up to `limit` for the entries appended but still
    /// applying; their writers need nothing `cut`'s caller may hold but a
    /// tree. `cut` must neither append here nor flush a tree, and be brief:
    /// the writer of the consensus log records through this journal.
    ///
    /// # Errors
    ///
    /// [`StorageError::CutNotReady`] when an entry has not applied in time,
    /// or while the beginning lost with the member's own tree is not made
    /// good: the trees then lack entries below the index.
    pub(crate) fn at_cut<R>(
        &self,
        limit: core::time::Duration,
        cut: impl FnOnce(u64) -> R,
    ) -> StorageResult<R> {
        if self.beginning_lost() {
            return Err(StorageError::CutNotReady {
                reason: "this member's own records were lost and its consensus log has not \
                         restored them yet"
                    .into(),
            });
        }
        let log = self
            .log
            .lock()
            .map_err(|_| StorageError::Io("local journal mutex poisoned".into()))?;
        let next = log.next_index();
        if self.coverage.prefix_past(next, limit).is_none() {
            return Err(StorageError::CutNotReady {
                reason: format!("a member-local record below {next} has not reached its trees"),
            });
        }
        let taken = cut(next);
        drop(log);
        Ok(taken)
    }

    /// Journal `writes` and apply them to `into`'s trees, durable before
    /// returning under [`LocalSync::BeforeUse`]. `seqno` draws the seqno they
    /// apply at, under the append lock: entries take seqnos in index order,
    /// and a writer waiting for the lock holds none a cut would wait for.
    /// `fold_seqno` hands out a seqno above every one applied so far, for a
    /// fold. Returns whether a compaction is due, and how urgently.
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
        seqno: impl FnOnce() -> u64,
        fold_seqno: impl Fn() -> u64,
    ) -> StorageResult<Compaction> {
        self.commit_ops(into, entry_ops(namespace, writes)?, sync, seqno, fold_seqno)
    }

    /// [`Self::commit`] for the ops of one entry.
    fn commit_ops(
        &self,
        into: Targets<'_>,
        ops: Vec<OplogOp>,
        sync: LocalSync,
        seqno: impl FnOnce() -> u64,
        fold_seqno: impl Fn() -> u64,
    ) -> StorageResult<Compaction> {
        let bytes = ops.iter().map(op_bytes).sum();
        let level = match sync {
            LocalSync::BeforeUse => Journal::Journal,
            LocalSync::Deferred => Journal::Cache,
        };
        // The append takes the ops and the apply after it needs them: an
        // apply before the append could reach a table ahead of its entry.
        // Local records are a few keys, so the copy is small.
        let applied = ops.clone();
        #[cfg(test)]
        run_on_append_wait(&self.log);
        let (index, seqno) = {
            let mut log = self
                .log
                .lock()
                .map_err(|_| StorageError::Io("local journal mutex poisoned".into()))?;
            let seqno = seqno();
            (log.append_ops(ops, seqno, level, bytes)?, seqno)
        };
        #[cfg(test)]
        run_after_append();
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
        if since < self.compact_every || since < self.put_off_until.load(Ordering::Relaxed) {
            return Ok(Compaction::NotDue);
        }
        // An interval so large that the multiple overflows is never overdue.
        let overdue = self.compact_every.checked_mul(OVERDUE_INTERVALS);
        Ok(if overdue.is_some_and(|overdue| since >= overdue) {
            Compaction::Overdue
        } else {
            Compaction::Due
        })
    }

    /// A due compaction stopped at a tree with no room for its tables. The
    /// journal is no shorter: it keeps every segment, also of what the trees
    /// before that one, or earlier portions of it, already hold in tables.
    /// The next try is an interval of entries away, not with the next record:
    /// each try syncs and writes tables, and the writer of the consensus log
    /// would pay for it at every commit point.
    pub(crate) fn put_off_compaction(&self) {
        // Asked for only once an interval of entries has gathered, so both
        // are counts of entries, far below u64::MAX.
        let until = self.since_compaction.load(Ordering::Relaxed) + self.compact_every;
        self.put_off_until.store(until, Ordering::Relaxed);
    }

    /// Fold the applied prefix, `next`, into the base of every one of `trees`
    /// that holds local records. `at` exceeds the seqno of every marker below
    /// it. What the recording tree's base says of the purges stays as it is;
    /// after a lost beginning that tree takes no base here, which would claim
    /// the entries it lost, only the one of a compaction.
    fn fold<'t>(
        &self,
        trees: impl IntoIterator<Item = (TreeId, &'t AnyTree)>,
        next: u64,
        folded: &mut coverage::FoldGuard<'_>,
        at: u64,
    ) {
        let beginning_lost = self.beginning_lost();
        for (id, tree) in trees {
            if beginning_lost && id == RECORDING {
                continue;
            }
            if self.holds_records(id) && self.coverage.based(id) < next {
                self.write_base(id, tree, next, at);
            }
        }
        folded.set_folded(next);
    }

    /// Write `next` as the base of tree `id`, the recording tree's with the
    /// bound recorded so far. Under the fold lock.
    fn write_base(&self, id: TreeId, tree: &AnyTree, next: u64, at: u64) {
        let bound = self.held_below.load(Ordering::Relaxed).to_be_bytes();
        let payload: &[u8] = if id == RECORDING { &bound } else { &[] };
        coverage::write_fold(
            tree,
            Domain::Local,
            self.coverage.based(id),
            next,
            payload,
            at,
        );
        self.coverage.note_based(id, next);
    }

    /// Whether tree `id` took a local entry, now or before this open.
    fn holds_records(&self, id: TreeId) -> bool {
        self.coverage.based(id) > 0 || self.coverage.touched_since(id, 0)
    }

    /// Fold the base of every tree that holds local records, flush those
    /// trees through `flush`, record in the recording tree that every tree
    /// holds what lies below, and only then drop the segments below.
    /// `trees` lists every tree that may hold an entry no table does, of
    /// every namespace, one being closed included: an entry is dropped only
    /// once each tree it reached covers it. A tree not listed is a dropped
    /// namespace's, whose entries nothing needs, or one closed for being
    /// idle, whose tables hold what it took. `fold_seqno` hands out a seqno
    /// above every one applied so far.
    ///
    /// # Errors
    ///
    /// A flush, the seal of the active segment or a removal fails, or
    /// `trees` lacks the recording tree.
    pub(crate) fn compact(
        &self,
        trees: impl FnOnce() -> Vec<(TreeId, AnyTree)>,
        fold_seqno: impl Fn() -> u64,
        flush: impl Fn(TreeId, &AnyTree) -> StorageResult<()>,
    ) -> StorageResult<()> {
        let below = {
            let mut folded = self.coverage.lock_folded();
            // The bound is taken before the trees are listed: an entry below
            // it was applied before, into a tree whose set was open by then,
            // so the list holds it. A namespace opened after the listing
            // takes only entries at or above the bound, which stay.
            let next = self.coverage.applied_prefix();
            // Drawn under the fold lock: a fold that ran before it wrote an
            // older base at a lower seqno, which must not hide this one.
            let at = fold_seqno();
            let trees = trees();
            #[cfg(test)]
            run_after_listing();
            let Some((_, recording)) = trees.iter().find(|(id, _)| *id == RECORDING) else {
                return Err(StorageError::PartitionNotFound {
                    name: RECORDING.name(),
                });
            };
            let others = || trees.iter().filter(|(id, _)| *id != RECORDING);
            self.fold(
                others().map(|(id, tree)| (*id, tree)),
                next,
                &mut folded,
                at,
            );
            for (id, tree) in others() {
                if self.holds_records(*id) {
                    flush(*id, tree)?;
                }
            }
            // Last, in one write with the recording tree's own base: from
            // here on every tree holds what lies below in its tables. It is
            // written even when that tree took no entry.
            self.held_below.store(next, Ordering::Relaxed);
            self.write_base(RECORDING, recording, next, fold_seqno());
            flush(RECORDING, recording)?;
            self.beginning_lost.store(false, Ordering::Release);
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
        self.put_off_until.store(0, Ordering::Relaxed);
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

/// Refuse the journal `found` when it lost an entry some tree of `covered`
/// does not account for, naming the first such run of indices and one such
/// tree. `excused` is as for [`first_uncovered`]. Returns one past the last
/// index the journal or a tree records, which is how far it looked: a tree
/// that covers an index past the journal's end tells the journal held it,
/// since every flush syncs the journal first, and proves nothing for another.
/// `shown` is as far as trees not in `covered` record, 0 when none does: they
/// tell of a loss and need not cover it themselves.
///
/// # Errors
///
/// [`StorageError::CoverageUnprovable`].
pub(crate) fn refuse_uncovered(
    found: &FoundLog,
    covered: &HashMap<TreeId, TreeCoverage>,
    shown: u64,
    excused: impl Fn(TreeId, &Range<u64>) -> bool,
) -> StorageResult<u64> {
    let next = covered
        .values()
        .map(TreeCoverage::next_uncovered)
        .fold(found.end().max(shown), u64::max);
    match first_uncovered(found.entries(), next, covered, excused) {
        None => Ok(next),
        Some((tree, missing)) => Err(StorageError::CoverageUnprovable {
            path: found.dir().display().to_string(),
            tree: tree.to_string(),
            from: missing.start,
            to: missing.end,
        }),
    }
}

/// The first hole of the journal some tree of `covered` does not cover, with
/// one such tree: a run of indices below `next` that `entries` lack (a purged
/// prefix, a segment lost from the middle or the end). Such a tree would
/// never be replayed an entry it may have missed. `excused(tree, hole)` tells
/// that the tree has nothing of the hole to account for.
fn first_uncovered(
    entries: &[OplogEntry],
    next: u64,
    covered: &HashMap<TreeId, TreeCoverage>,
    excused: impl Fn(TreeId, &Range<u64>) -> bool,
) -> Option<(TreeId, Range<u64>)> {
    let mut holes: Vec<Range<u64>> = Vec::new();
    let mut expected = 0u64;
    for entry in entries {
        if entry.index > expected {
            holes.push(expected..entry.index);
        }
        // Indices are far below u64::MAX: one per commit.
        expected = expected.max(entry.index + 1);
    }
    if next > expected {
        holes.push(expected..next);
    }
    holes.into_iter().find_map(|hole| {
        let (&tree, _) = covered.iter().find(|&(&tree, c)| {
            let base = c.base().map_or(0, |(base, _)| base);
            !excused(tree, &hole) && !(hole.start.max(base)..hole.end).all(|i| c.contains(i, 0))
        })?;
        Some((tree, hole))
    })
}

#[cfg(test)]
mod tests;
