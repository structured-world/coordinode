//! Physical apply coverage: which journal entries each partition tree holds.
//!
//! A commit's timestamp is its MVCC version, not evidence of where it
//! physically is. A commit that reserved its timestamp early can reach the
//! memtable after a later one was flushed, so "the tree's highest persisted
//! seqno is at least the entry's ts" says nothing about whether the entry
//! itself survived a crash. Coverage answers that question exactly, per tree,
//! in the source's own index space (the embedded journal index).
//!
//! The record lives in the tree it describes, under a reserved key namespace
//! (every key whose first byte is `0x00`), so the tree's own memtable install
//! and flush publish it together with the data it covers:
//!
//! - every apply writes a marker key `0x00 "cov:" be_u64(index)` in the same
//!   lsm batch as the entry's point writes, after the entry's range
//!   tombstones: a flush persists memtables as a prefix in seal order, so a
//!   persisted marker implies every effect of that entry in this tree is
//!   persisted too;
//! - a fold writes `0x00 "cov-base"` = `next` (every index below `next` is
//!   covered) and then one range tombstone over the markers below `next`, at
//!   a seqno above every marker it removes. The base lands first, so a crash
//!   between the two only leaves redundant markers behind.
//!
//! An index is covered in a tree iff it is below the tree's base or its
//! marker exists.

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::sync::Arc;

use lsm_tree::{AbstractTree, AnyTree, Guard, SeqNo};

use crate::engine::partition::Partition;
use crate::engine::scope::{NamespaceId, Scope, TreeId};
use crate::engine::{StorageGuard, StorageIter};
use crate::error::{StorageError, StorageResult};

/// What [`ON_WAIT`] runs.
#[cfg(test)]
type WaitHook = Box<dyn FnOnce()>;

#[cfg(test)]
std::thread_local! {
    /// Runs once when this thread starts to wait for an entry still applying,
    /// so a test knows that it waits. It must not touch the coverage.
    pub(crate) static ON_WAIT: core::cell::RefCell<Option<WaitHook>> =
        const { core::cell::RefCell::new(None) };
}

/// Run this thread's [`ON_WAIT`] hook, if one is set.
#[cfg(test)]
fn run_on_wait() {
    let hook = ON_WAIT.with(|hook| hook.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// First key past the engine-reserved namespace. Every user key sorts at or
/// above it; every coverage key sorts below it.
pub(crate) const USER_KEYSPACE_START: &[u8] = &[0x01];

/// How many applied indices accumulate as markers before the commit path
/// folds them into the base.
pub(crate) const FOLD_EVERY: u64 = 4096;

/// The index space a coverage record is kept in. Each source of applied
/// entries numbers them its own way, so each keeps its own record: a store
/// that moved from one to the other must never read one's indices as the
/// other's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Domain {
    /// The embedded journal's entry index.
    Journal,
    /// The Raft log index; `sub` is the proposal's position in its entry.
    Raft,
    /// The member-local journal's entry index: this member's own recovery
    /// records on a store whose log is a consensus log.
    Local,
}

impl Domain {
    const fn tag(self) -> u8 {
        match self {
            Self::Journal => b'j',
            Self::Raft => b'r',
            Self::Local => b'l',
        }
    }

    /// The fold record: every index below the stored value is covered.
    pub(crate) const fn base_key(self) -> [u8; 4] {
        [0x00, b'c', self.tag(), b'b']
    }

    /// The marker for `(index, sub)`; `sub` orders the several applies one
    /// source entry can carry and is 0 when an entry is one apply.
    pub(crate) fn marker_key(self, index: u64, sub: u32) -> [u8; MARKER_LEN] {
        let mut key = [0u8; MARKER_LEN];
        key[..4].copy_from_slice(&[0x00, b'c', self.tag(), b'm']);
        key[4..12].copy_from_slice(&index.to_be_bytes());
        key[12..].copy_from_slice(&sub.to_be_bytes());
        key
    }

    /// Exclusive end of this domain's marker range.
    pub(crate) const fn marker_end(self) -> [u8; 4] {
        [0x00, b'c', self.tag(), b'n']
    }
}

pub(crate) const MARKER_LEN: usize = 16;

/// The record of a tree whose whole content was replaced and that does not
/// serve the views of the group's log yet: the retention floor that
/// replacement left. Beside the Raft base, outside its markers' range.
const REPLACED_KEY: [u8; 4] = [0x00, b'c', b'r', b'f'];

/// `read`, a record of a tree's own. A damaged one is no record when the tree
/// is `owed` a rebuild, which does not trust it; any other tree's is an
/// error, for nothing would make the tree whole again.
///
/// # Errors
///
/// The error of `read`, or `owed` cannot be told.
pub(crate) fn none_if_owed<T: Default>(
    read: StorageResult<T>,
    owed: impl FnOnce() -> StorageResult<bool>,
) -> StorageResult<T> {
    match read {
        Err(e) if e.is_data_damage() && owed()? => {
            tracing::warn!(error = %e, "a record of a tree owed a rebuild is damaged");
            Ok(T::default())
        }
        read => read,
    }
}

/// Record that `tree`'s content was just replaced and that its floor stands
/// where the replacement put it. Written under the replacement's rebuild
/// intent and before the base that ends it, so it is on disk by the time the
/// intent goes: a crash leaves the record or a rebuild still owed.
pub(crate) fn write_replaced(tree: &AnyTree, seqno: SeqNo) {
    tree.insert(REPLACED_KEY, tree.retention_floor().to_be_bytes(), seqno);
}

/// The record as a table's replacement carries it among the new rows: the
/// floor is set by the install itself, so it is left empty until
/// [`write_replaced`], or [`complete_replaced`] when the process stopped
/// between the two, puts it in.
#[cfg(feature = "columnar")]
pub(crate) const REPLACED_JUST_NOW: ([u8; 4], &[u8]) = (REPLACED_KEY, &[]);

/// Put the floor into the record of a table's replacement the process
/// stopped right after. For a tree nobody else has reached since it was
/// opened: its floor is still the one the replacement left, whose member held
/// the collection of history below it. `repaired` says that opening the tree
/// repaired it, and what the floor is now is the repair's: it is then never
/// taken for the replacement's.
///
/// # Errors
///
/// The tree cannot be read, or the record cannot be made durable.
#[cfg(feature = "columnar")]
pub(crate) fn complete_replaced(tree: &AnyTree, repaired: bool) -> StorageResult<()> {
    if tree
        .get(REPLACED_KEY, SeqNo::MAX)?
        .is_none_or(|value| !value.is_empty())
    {
        return Ok(());
    }
    let floor = if repaired { 0 } else { tree.retention_floor() };
    // Just above the replacement's rows, so below whatever the store's clock
    // stamps on the record's removal.
    let at = tree.get_highest_seqno().map_or(0, |highest| highest + 1);
    tree.insert(REPLACED_KEY, floor.to_be_bytes(), at);
    tree.flush_active_memtable(0)?;
    tree.persist_flushes()?;
    Ok(())
}

/// The floor the replacement recorded by [`write_replaced`] left; `None` for
/// a tree that holds no such record.
pub(crate) fn replaced_floor(tree: &AnyTree) -> StorageResult<Option<SeqNo>> {
    let Some(value) = tree.get(REPLACED_KEY, SeqNo::MAX)? else {
        return Ok(None);
    };
    let floor = <[u8; 8]>::try_from(&*value).map_err(|_| {
        StorageError::Serialization(format!(
            "the floor of a replaced tree holds {} bytes, expected 8",
            value.len()
        ))
    })?;
    Ok(Some(SeqNo::from_be_bytes(floor)))
}

/// Drop the record of [`write_replaced`]: the tree serves the log's views.
pub(crate) fn clear_replaced(tree: &AnyTree, seqno: SeqNo) {
    tree.remove(REPLACED_KEY, seqno);
}

/// What the deployment's records tree says of the trees of a namespace
/// created through the group's log. A namespace's trees are made when it is
/// first used, so one without a base is either of a namespace not used yet or
/// lost, and only this record tells the two apart.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Opening {
    /// Its trees were never opened: no entry the records tree covers wrote
    /// to them. Written in the batch that creates the namespace.
    Never,
    /// Its trees were first opened when every entry below `next` had been
    /// applied: none of those wrote to them, any later one may have.
    /// `payload` describes entry `next - 1`, as in a base.
    At { next: u64, payload: Vec<u8> },
}

/// What every [`Opening`] record's key starts with, beside the Raft base and
/// past its markers' range; the namespace's id follows.
const OPENING_PREFIX: [u8; 4] = [0x00, b'c', b'r', b'o'];

/// The row that says, in the rebuild intent of the records tree, where that
/// tree stood when its rebuild began: a base. No entry below it wrote to a
/// namespace recorded as [`Opening::Never`], then or later. Only the intent's
/// is ever read, and it is never put into the tree.
pub(crate) const REBUILD_BOUND_KEY: [u8; 4] = [0x00, b'c', b'r', b'u'];

/// The namespace whose [`Opening`] record is stored at `key`; `None` for any
/// other key.
pub(crate) fn opening_of(key: &[u8]) -> Option<NamespaceId> {
    let id = key.strip_prefix(&OPENING_PREFIX)?;
    Some(NamespaceId::from_raw(u64::from_be_bytes(
        id.try_into().ok()?,
    )))
}

/// The base stored at [`REBUILD_BOUND_KEY`] among the rows an intent keeps.
pub(crate) fn rebuild_bound(kept: &[(Vec<u8>, Vec<u8>)]) -> StorageResult<Option<(u64, Vec<u8>)>> {
    let Some((_, value)) = kept.iter().find(|(key, _)| *key == REBUILD_BOUND_KEY) else {
        return Ok(None);
    };
    let (next, payload) = decode_base(value)?;
    Ok(Some((next, payload.to_vec())))
}

/// The key of `namespace`'s [`Opening`] record in the records tree.
pub(crate) fn opening_key(namespace: NamespaceId) -> [u8; 12] {
    let mut key = [0u8; 12];
    key[..4].copy_from_slice(&OPENING_PREFIX);
    key[4..].copy_from_slice(&namespace.as_raw().to_be_bytes());
    key
}

impl Opening {
    /// The record's value: empty for [`Self::Never`], a base otherwise.
    pub(crate) fn encode(&self) -> Vec<u8> {
        match self {
            Self::Never => Vec::new(),
            Self::At { next, payload } => encode_base(*next, payload),
        }
    }

    /// `namespace`'s record in `records`, the deployment's records tree;
    /// `None` when it holds none.
    pub(crate) fn read(records: &AnyTree, namespace: NamespaceId) -> StorageResult<Option<Self>> {
        let Some(value) = records.get(opening_key(namespace), SeqNo::MAX)? else {
            return Ok(None);
        };
        if value.is_empty() {
            return Ok(Some(Self::Never));
        }
        let (next, payload) = decode_base(&value)?;
        Ok(Some(Self::At {
            next,
            payload: payload.to_vec(),
        }))
    }

    pub(crate) fn write(&self, records: &AnyTree, namespace: NamespaceId, seqno: SeqNo) {
        records.insert(opening_key(namespace), self.encode(), seqno);
    }
}

/// Every [`Opening`] record of `records` as stored, in key order.
pub(crate) fn openings(records: &AnyTree) -> StorageResult<Vec<(Vec<u8>, Vec<u8>)>> {
    records
        .prefix(OPENING_PREFIX, SeqNo::MAX, None)
        .map(|guard| {
            let (key, value) = guard.into_inner()?;
            Ok((key.to_vec(), value.to_vec()))
        })
        .collect()
}

/// The coverage marker one apply writes into every tree it touches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Mark {
    pub(crate) domain: Domain,
    pub(crate) index: u64,
    pub(crate) sub: u32,
}

impl Mark {
    /// The marker of entry `index` of the store's own journal, one apply.
    #[cfg(feature = "columnar")]
    pub(crate) fn of_journal(index: u64) -> Self {
        Self {
            domain: Domain::Journal,
            index,
            sub: 0,
        }
    }

    pub(crate) fn key(self) -> [u8; MARKER_LEN] {
        self.domain.marker_key(self.index, self.sub)
    }
}

/// The `(index, sub)` a marker key names, or `None` for a malformed key.
fn decode_marker(key: &[u8]) -> Option<(u64, u32)> {
    if key.len() != MARKER_LEN {
        return None;
    }
    let (index, sub) = key.get(4..)?.split_first_chunk::<8>()?;
    let sub: [u8; 4] = sub.try_into().ok()?;
    Some((u64::from_be_bytes(*index), u32::from_be_bytes(sub)))
}

/// The base value covering every index below `next`, followed by the
/// source's own description of its last covered entry (empty when the source
/// needs none).
pub(crate) fn encode_base(next: u64, payload: &[u8]) -> Vec<u8> {
    let mut value = Vec::with_capacity(8 + payload.len());
    value.extend_from_slice(&next.to_be_bytes());
    value.extend_from_slice(payload);
    value
}

fn decode_base(value: &[u8]) -> StorageResult<(u64, &[u8])> {
    let (next, payload) = value.split_first_chunk::<8>().ok_or_else(|| {
        StorageError::Serialization(format!(
            "coverage base holds {} bytes, expected at least 8",
            value.len()
        ))
    })?;
    Ok((u64::from_be_bytes(*next), payload))
}

/// `tree`'s own base in `domain`, with its payload.
pub(crate) fn read_base(tree: &AnyTree, domain: Domain) -> StorageResult<Option<(u64, Vec<u8>)>> {
    let Some(value) = tree.get(domain.base_key(), SeqNo::MAX)? else {
        return Ok(None);
    };
    let (next, payload) = decode_base(&value)?;
    Ok(Some((next, payload.to_vec())))
}

/// Whether `key` belongs to the engine-reserved namespace.
#[inline]
pub(crate) fn is_reserved(key: &[u8]) -> bool {
    key.first() == Some(&0x00)
}

/// A user-data range tombstone never starts in the reserved namespace: a
/// delete of "everything from the empty key" means everything the user wrote.
pub(crate) fn clamp_user_start(start: &[u8]) -> &[u8] {
    if start < USER_KEYSPACE_START {
        USER_KEYSPACE_START
    } else {
        start
    }
}

/// Scan `prefix` of `part`'s `tree` at `seqno`, never yielding a reserved
/// key. An empty prefix means the user keyspace, not the whole tree.
pub(crate) fn user_prefix(
    part: crate::engine::partition::Partition,
    tree: &AnyTree,
    prefix: &[u8],
    seqno: SeqNo,
) -> StorageIter {
    let guard = move |inner| StorageGuard::raw(part, inner);
    match prefix.first() {
        None => Box::new(tree.range(USER_KEYSPACE_START.., seqno, None).map(guard)),
        Some(0x00) => Box::new(std::iter::empty()),
        Some(_) => Box::new(tree.prefix(prefix, seqno, None).map(guard)),
    }
}

/// The durable coverage of one tree in one domain, read when it opens.
#[derive(Debug, Default)]
pub(crate) struct TreeCoverage {
    /// `None` when the tree carries no coverage record at all.
    base: Option<u64>,
    /// The source's description of the last entry the base covers.
    base_payload: Vec<u8>,
    /// Marked `(index, sub)` pairs at or above the base.
    sparse: BTreeSet<(u64, u32)>,
}

impl TreeCoverage {
    /// Read the base and the markers above it, at the latest version.
    pub(crate) fn read(tree: &AnyTree, domain: Domain) -> StorageResult<Self> {
        let (base, base_payload) = read_base(tree, domain)?
            .map_or((None, Vec::new()), |(next, payload)| (Some(next), payload));
        let from = domain.marker_key(base.unwrap_or(0), 0);
        let end = domain.marker_end();
        let mut sparse = BTreeSet::new();
        for guard in tree.range(from.as_slice()..end.as_slice(), SeqNo::MAX, None) {
            let (key, _) = guard.into_inner()?;
            let marker = decode_marker(&key).ok_or_else(|| {
                StorageError::Serialization(format!(
                    "coverage marker key holds {} bytes, expected {MARKER_LEN}",
                    key.len()
                ))
            })?;
            sparse.insert(marker);
        }
        Ok(Self {
            base,
            base_payload,
            sparse,
        })
    }

    /// The base (every index below it covered) and its payload.
    pub(crate) fn base(&self) -> Option<(u64, &[u8])> {
        self.base.map(|next| (next, self.base_payload.as_slice()))
    }

    /// Whether the tree carries a coverage record (a base).
    pub(crate) fn has_record(&self) -> bool {
        self.base.is_some()
    }

    /// Take `next` for the base of a tree without one of its own.
    pub(crate) fn place(&mut self, next: u64, payload: Vec<u8>) {
        debug_assert!(self.base.is_none(), "a tree's own base stands");
        self.base = Some(next);
        self.base_payload = payload;
    }

    /// The indices this tree holds markers for above its base.
    pub(crate) fn marked_indices(&self) -> impl Iterator<Item = u64> + '_ {
        self.sparse.iter().map(|&(index, _)| index)
    }

    /// The applies below `next` this tree holds markers for above its base.
    #[cfg(feature = "columnar")]
    pub(crate) fn marked_below(&self, next: u64) -> impl Iterator<Item = (u64, u32)> + '_ {
        self.sparse.range(..(next, 0)).copied()
    }

    /// One past the highest index this tree records as covered.
    pub(crate) fn next_uncovered(&self) -> u64 {
        let above = self.sparse.last().map_or(0, |&(i, _)| i + 1);
        self.base.unwrap_or(0).max(above)
    }

    /// Whether apply `sub` of source entry `index` is physically in this tree.
    pub(crate) fn contains(&self, index: u64, sub: u32) -> bool {
        index < self.base.unwrap_or(0) || self.sparse.contains(&(index, sub))
    }
}

/// The journal indices applied in this process: every index below `next`,
/// plus the ones above it that finished out of order.
#[derive(Debug)]
pub(crate) struct AppliedSet {
    next: u64,
    above: BTreeSet<u64>,
}

impl AppliedSet {
    /// Every index below `next` is applied.
    pub(crate) fn starting_at(next: u64) -> Self {
        Self {
            next,
            above: BTreeSet::new(),
        }
    }

    /// Record that `index` is applied in every tree it touches.
    pub(crate) fn mark(&mut self, index: u64) {
        if index < self.next {
            return;
        }
        if index > self.next {
            self.above.insert(index);
            return;
        }
        self.next += 1;
        while self.above.remove(&self.next) {
            self.next += 1;
        }
    }

    /// The contiguous applied prefix: every index below it is applied.
    pub(crate) fn next(&self) -> u64 {
        self.next
    }

    /// Indices above the prefix that are applied.
    pub(crate) fn above(&self) -> impl Iterator<Item = u64> + '_ {
        self.above.iter().copied()
    }
}

/// The engine's coverage state: what was applied, and what was folded.
#[derive(Debug)]
pub(crate) struct Coverage {
    applied: parking_lot::Mutex<AppliedSet>,
    /// Woken whenever an index is marked applied, for a reader waiting on the
    /// prefix.
    prefix_moved: parking_lot::Condvar,
    /// The base last written to every tree. Held for the whole fold so two
    /// folds never interleave their base and tombstone writes.
    folded: parking_lot::Mutex<u64>,
    /// Lock-free copy of `folded` for the commit path's "is a fold due" test.
    folded_hint: AtomicU64,
    /// The bound of the last purge, as the records tree's base carries it
    /// ([`crate::engine::closed_sets`]): whatever writes that base again
    /// keeps it. Changed under the fold lock only.
    purged_below: AtomicU64,
    /// Per `STORAGE COLUMNAR` table of a namespace, the indices marked in its
    /// tree and not folded yet: a table fold removes them by name.
    #[cfg(feature = "columnar")]
    table_markers: parking_lot::Mutex<HashMap<(NamespaceId, String), Vec<u64>>>,
    /// The system set's trees' counters.
    system: TreeCounters,
    /// Each namespace's trees' counters, added the first time one of its
    /// trees is noted. no-std: spin::RwLock
    namespaces: parking_lot::RwLock<HashMap<NamespaceId, Arc<TreeCounters>>>,
}

/// What a fold reads of each tree of one set, by partition
/// ([`Partition::position`]).
#[derive(Debug)]
struct TreeCounters {
    /// One past the highest index applied to the tree in this process; 0
    /// when none was. A fold writes only the trees an index in its range
    /// reached: a tree no entry of the range touched holds no marker there
    /// to fold, and a base for it would only make a table to flush.
    touched: [AtomicU64; Partition::COUNT],
    /// The base this process last wrote to the tree; 0 before the first. A
    /// fold removes the tree's markers from here up.
    based: [AtomicU64; Partition::COUNT],
}

impl Default for TreeCounters {
    fn default() -> Self {
        Self {
            touched: core::array::from_fn(|_| AtomicU64::new(0)),
            based: core::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

/// Which trees a fold writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FoldScope {
    /// The trees an entry of the folded range reached: the routine fold that
    /// keeps markers from piling up.
    Touched,
    /// Every open tree: before a checkpoint, whose replay floor is the lowest
    /// base.
    All,
}

impl Coverage {
    /// Coverage after an open that left every index below `next` applied.
    pub(crate) fn new(next: u64) -> Self {
        Self {
            applied: parking_lot::Mutex::new(AppliedSet::starting_at(next)),
            prefix_moved: parking_lot::Condvar::new(),
            // The trees may still hold markers from before the open, so the
            // first fold removes markers from index 0.
            folded: parking_lot::Mutex::new(0),
            folded_hint: AtomicU64::new(0),
            purged_below: AtomicU64::new(0),
            #[cfg(feature = "columnar")]
            table_markers: parking_lot::Mutex::new(HashMap::new()),
            system: TreeCounters::default(),
            namespaces: parking_lot::RwLock::new(HashMap::new()),
        }
    }

    /// The bound of the last purge the records tree's base carries.
    pub(crate) fn purged_below(&self) -> u64 {
        self.purged_below.load(Ordering::Acquire)
    }

    /// Take `below` for the bound of the last purge, which the records tree
    /// carries durably.
    pub(crate) fn set_purged_below(&self, below: u64) {
        self.purged_below.store(below, Ordering::Release);
    }

    /// The payload of a journal base of tree `id`: the bound of the last
    /// purge in the deployment's records tree, nothing in any other.
    pub(crate) fn journal_payload(&self, id: TreeId) -> Vec<u8> {
        if id == TreeId::system(Partition::Deployment) {
            self.purged_below().to_be_bytes().to_vec()
        } else {
            Vec::new()
        }
    }

    /// Run `read` on the counters of `tree`'s set, made now for a namespace
    /// noted the first time.
    fn with_counters<R>(&self, tree: TreeId, read: impl FnOnce(&TreeCounters) -> R) -> R {
        let Scope::Namespace(namespace) = tree.scope else {
            return read(&self.system);
        };
        if let Some(counters) = self.namespaces.read().get(&namespace) {
            return read(counters);
        }
        let counters = Arc::clone(self.namespaces.write().entry(namespace).or_default());
        read(&counters)
    }

    /// The base this process last wrote to `tree`.
    pub(crate) fn based(&self, tree: TreeId) -> u64 {
        self.with_counters(tree, |c| {
            c.based[tree.part.position()].load(Ordering::Acquire)
        })
    }

    /// Record that `tree` now carries the base `next`.
    pub(crate) fn note_based(&self, tree: TreeId, next: u64) {
        self.with_counters(tree, |c| {
            c.based[tree.part.position()].fetch_max(next, Ordering::AcqRel);
        });
    }

    /// Record that entry `index` applied effects to `tree`. Called before the
    /// entry is marked applied, so a fold that covers `index` sees it.
    pub(crate) fn note_touched(&self, tree: TreeId, index: u64) {
        // Indices are far below u64::MAX: one per commit.
        self.with_counters(tree, |c| {
            c.touched[tree.part.position()].fetch_max(index + 1, Ordering::AcqRel);
        });
    }

    /// Whether an entry at or above `from` reached `tree`.
    pub(crate) fn touched_since(&self, tree: TreeId, from: u64) -> bool {
        self.with_counters(tree, |c| {
            c.touched[tree.part.position()].load(Ordering::Acquire) > from
        })
    }

    /// Record that namespace `namespace`'s table `table` now holds the marker
    /// for `index`.
    #[cfg(feature = "columnar")]
    pub(crate) fn note_table_marker(&self, namespace: NamespaceId, table: &str, index: u64) {
        let mut markers = self.table_markers.lock();
        match markers.get_mut(&(namespace, table.to_owned())) {
            Some(indices) => indices.push(index),
            None => {
                markers.insert((namespace, table.to_owned()), vec![index]);
            }
        }
    }

    /// Take, per table of a namespace, the unfolded markers below `next`; the
    /// ones at or above it stay for a later fold.
    #[cfg(feature = "columnar")]
    pub(crate) fn take_table_markers_below(
        &self,
        next: u64,
    ) -> Vec<((NamespaceId, String), Vec<u64>)> {
        let mut markers = self.table_markers.lock();
        let mut taken = Vec::new();
        markers.retain(|table, indices| {
            let (below, above): (Vec<u64>, Vec<u64>) = indices.iter().partition(|&&i| i < next);
            if !below.is_empty() {
                taken.push((table.clone(), below));
            }
            *indices = above;
            !indices.is_empty()
        });
        taken
    }

    /// Record `index` as applied; returns whether a fold is due.
    pub(crate) fn mark_applied(&self, index: u64) -> bool {
        let next = {
            let mut applied = self.applied.lock();
            applied.mark(index);
            applied.next()
        };
        self.prefix_moved.notify_all();
        // `folded` is only ever set to an applied prefix, and the prefix never
        // shrinks, so it cannot exceed `next`.
        let folded = self.folded_hint.load(Ordering::Relaxed);
        debug_assert!(
            folded <= next,
            "folded coverage ahead of the applied prefix"
        );
        next - folded >= FOLD_EVERY
    }

    pub(crate) fn applied_prefix(&self) -> u64 {
        self.applied.lock().next()
    }

    /// The applied prefix and the applied indices above it, read together.
    pub(crate) fn applied_snapshot(&self) -> (u64, Vec<u64>) {
        let applied = self.applied.lock();
        (applied.next(), applied.above().collect())
    }

    /// The applied prefix once it covers every index applied when this is
    /// called: the entries before the highest one applied, still applying
    /// now, have applied too. `None` when they did not within `limit`.
    pub(crate) fn prefix_past_applied(&self, limit: core::time::Duration) -> Option<u64> {
        let applied = self.applied.lock();
        // One past the highest index applied: what the prefix must reach.
        let target = applied
            .above()
            .max()
            .map_or(applied.next(), |highest| highest + 1);
        self.prefix_reaching(applied, target, limit)
    }

    /// The applied prefix once every index below `target` is applied; `None`
    /// when one still was not after `limit`.
    pub(crate) fn prefix_past(&self, target: u64, limit: core::time::Duration) -> Option<u64> {
        self.prefix_reaching(self.applied.lock(), target, limit)
    }

    fn prefix_reaching(
        &self,
        mut applied: parking_lot::MutexGuard<'_, AppliedSet>,
        target: u64,
        limit: core::time::Duration,
    ) -> Option<u64> {
        let deadline = std::time::Instant::now() + limit;
        while applied.next() < target {
            // Under the lock an apply is recorded with: none is missed between
            // this and the wait.
            #[cfg(test)]
            run_on_wait();
            if self
                .prefix_moved
                .wait_until(&mut applied, deadline)
                .timed_out()
                && applied.next() < target
            {
                return None;
            }
        }
        Some(applied.next())
    }

    /// Serialize folds: the guard holds the base last written to every tree.
    pub(crate) fn lock_folded(&self) -> FoldGuard<'_> {
        FoldGuard {
            guard: self.folded.lock(),
            hint: &self.folded_hint,
        }
    }

    /// Like [`Self::lock_folded`], but gives up when a fold is running.
    pub(crate) fn try_lock_folded(&self) -> Option<FoldGuard<'_>> {
        self.folded.try_lock().map(|guard| FoldGuard {
            guard,
            hint: &self.folded_hint,
        })
    }
}

/// Exclusive access to the folded base while a fold writes it.
pub(crate) struct FoldGuard<'a> {
    guard: parking_lot::MutexGuard<'a, u64>,
    hint: &'a AtomicU64,
}

impl FoldGuard<'_> {
    /// The base last written to every tree.
    pub(crate) fn folded(&self) -> u64 {
        *self.guard
    }

    /// Record that every tree now holds base `next`.
    pub(crate) fn set_folded(&mut self, next: u64) {
        *self.guard = next;
        self.hint.store(next, Ordering::Relaxed);
    }
}

/// Write the fold of every index below `next` into a partition tree: the base
/// first, then the tombstone over the markers from `from`. `seqno` must
/// exceed the seqno of every marker below `next`.
pub(crate) fn write_fold(
    tree: &AnyTree,
    domain: Domain,
    from: u64,
    next: u64,
    payload: &[u8],
    seqno: SeqNo,
) {
    tree.insert(domain.base_key(), encode_base(next, payload), seqno);
    if from < next {
        tree.remove_range(
            domain.marker_key(from, 0).to_vec(),
            domain.marker_key(next, 0).to_vec(),
            seqno,
        );
    }
}

/// [`write_fold`] for a `STORAGE COLUMNAR` table tree. A columnar table is
/// written only by its own rows, so its markers are few and known, and each
/// is removed by a point tombstone rather than a range one: `markers` are the
/// applies below `next` marked in this table since its last fold.
#[cfg(feature = "columnar")]
pub(crate) fn write_table_fold(
    tree: &AnyTree,
    domain: Domain,
    next: u64,
    payload: &[u8],
    markers: impl IntoIterator<Item = (u64, u32)>,
    seqno: SeqNo,
) {
    tree.insert(domain.base_key(), encode_base(next, payload), seqno);
    for (index, sub) in markers {
        tree.remove(domain.marker_key(index, sub), seqno);
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
