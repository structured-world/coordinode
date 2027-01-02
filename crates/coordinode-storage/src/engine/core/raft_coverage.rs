//! Apply coverage in the Raft log's index space.
//!
//! The Raft state machine applies entries serially, but the partition trees
//! flush independently, so after a crash each tree holds its own prefix of
//! the applied entries, and the state machine's own "last applied" record is
//! just another key in one of them. Each tree therefore records which
//! `(log index, proposal position)` applies it holds, exactly as it does for
//! the embedded journal (see `engine::coverage`), and the state machine
//! resumes from the lowest covered prefix, skipping per tree what a tree
//! already holds.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use coordinode_core::namespace::NamespaceState;
use coordinode_core::txn::proposal::Mutation;
use lsm_tree::AbstractTree;

use super::namespace_gates::Turn;
use super::replacement::RowsCopy;
use super::{
    CheckpointUse, Deployment, PartitionRepair, RecordRoom, Rows, StorageEngine,
    claim_checkpoint_dir, namespace_open,
};
use crate::engine::MAX_DERIVED_EFFECTS;
use crate::engine::coverage::{self, Domain, Mark, Opening, TreeCoverage, none_if_owed};
use crate::engine::open_sets::SetTrees;
use crate::engine::partition::Partition;
use crate::engine::scope::{NamespaceId, Scope, TreeId};
use crate::error::{StorageError, StorageResult};

/// Directory under the data dir where partitions are captured for a copy to
/// another node. Nothing under it outlives the copy; the engine clears what
/// a crash left behind when it opens.
pub(super) const PARTITION_CAPTURE_DIR: &str = "partition-capture";

/// What [`Deployment::trees_owed_at`] holds while a tree the store serves is
/// owed a rebuild: like `u64::MAX` past every log position, so an applied entry
/// asks nothing, but no view is settled.
const AWAITS_REBUILD: u64 = u64::MAX - 1;

/// What [`BEFORE_FIRST_PUBLISH`] runs.
#[cfg(test)]
type FirstPublishHook = Box<dyn FnOnce()>;

#[cfg(test)]
std::thread_local! {
    /// Runs once on this thread between the bounds a namespace opened for the
    /// first time takes and the publication of its trees.
    static BEFORE_FIRST_PUBLISH: core::cell::RefCell<Option<FirstPublishHook>> =
        const { core::cell::RefCell::new(None) };
}

/// What applying one proposal of a Raft entry did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RaftApplied {
    /// How many of its mutations landed.
    pub landed: usize,
    /// Why the unit was left out whole, told to its proposer; `None` when it
    /// applied.
    pub skipped: Option<coordinode_core::txn::proposal::UnitSkip>,
}

/// Where this node's Raft applies stand: one past the last applied entry,
/// and, per tree, the entry below which the tree already holds everything
/// because it was installed from a peer further along.
///
/// The Raft state machine owns it and changes it only while applying;
/// anything else reads or changes it through a [`RaftApplyFence`], with the
/// applies paused.
#[derive(Debug, Default)]
pub struct RaftApplyState {
    next: u64,
    /// The trees that held entries the applies had not reached. Dropped
    /// together once the applies reach the furthest of them, one passed
    /// earlier staying until then, so the check every applied mutation makes
    /// is a lookup in an empty map but for the time between a tree's install
    /// from a peer, or a restart with trees further along than others, and
    /// the applies catching up.
    ahead: rustc_hash::FxHashMap<TreeId, Ahead>,
    /// As `ahead`, the floors of the `STORAGE COLUMNAR` tables, by the
    /// namespace and the id of the table's tree.
    tables: rustc_hash::FxHashMap<NamespaceId, rustc_hash::FxHashMap<String, u64>>,
    /// The highest `through` among the trees and floor among the tables.
    furthest: u64,
}

/// What a tree further along than the applies holds.
#[derive(Debug, Default, Clone, Copy)]
struct Ahead {
    /// Every entry below this: the tree's floor.
    below: u64,
    /// Entries up to this one exclusive, not every one between: what a tree
    /// flushed of its own before a crash.
    through: u64,
}

impl RaftApplyState {
    /// Applies standing at `next`, with no tree ahead of them.
    #[must_use]
    pub fn new(next: u64) -> Self {
        Self {
            next,
            ..Self::default()
        }
    }

    /// One past the last applied entry.
    #[must_use]
    pub fn next(&self) -> u64 {
        self.next
    }

    /// Record that entry `index` was applied.
    pub fn applied(&mut self, index: u64) {
        self.next = index + 1;
        if self.furthest != 0 && self.next >= self.furthest {
            // The allocations go too: a restart can bring back every tree.
            self.reset(self.next);
        }
    }

    /// Every tree now holds exactly the entries below `next`: a snapshot
    /// install.
    pub fn reset(&mut self, next: u64) {
        *self = Self::new(next);
    }

    /// Whether `tree` already holds entry `index`, because it was installed
    /// at a later position than the applies had reached.
    #[must_use]
    pub fn skips<'t>(&self, tree: impl Into<UnitTree<'t>>, index: u64) -> bool {
        match tree.into() {
            UnitTree::Partition(tree) => index < self.floor(tree),
            UnitTree::Table { namespace, id } => self
                .tables
                .get(&namespace)
                .and_then(|of| of.get(id))
                .is_some_and(|&below| index < below),
        }
    }

    /// The entry below which `tree` holds everything, for a tree that stood
    /// ahead of the applies; `0` for one that did not. A floor the applies
    /// have passed can still be told, until they pass the furthest tree: only
    /// one above [`Self::next`] says the tree is ahead.
    #[must_use]
    pub fn floor(&self, tree: TreeId) -> u64 {
        self.ahead.get(&tree).map_or(0, |held| held.below)
    }

    /// `tree` now holds every entry below `next`.
    pub fn raise_floor(&mut self, tree: TreeId, next: u64) {
        self.note_held(tree, next, next);
    }

    /// The columnar table with the tree `id` of `namespace` now holds every
    /// entry below `next`.
    pub fn raise_table_floor(&mut self, namespace: NamespaceId, id: String, next: u64) {
        let below = self
            .tables
            .entry(namespace)
            .or_default()
            .entry(id)
            .or_default();
        *below = (*below).max(next);
        self.furthest = self.furthest.max(next);
    }

    /// `tree` holds every entry below `below` and some of those up to
    /// `through`, exclusive.
    pub fn note_held(&mut self, tree: TreeId, below: u64, through: u64) {
        let held = self.ahead.entry(tree).or_default();
        held.below = held.below.max(below);
        held.through = held.through.max(through);
        self.furthest = self.furthest.max(through);
    }

    /// Refuse to replace `tree` with content holding the entries below
    /// `next` when the applies, or the tree itself, stand past that: neither
    /// brings the entries between again, and the replacement would lose them.
    ///
    /// # Errors
    ///
    /// [`StorageError::PositionBehind`].
    pub fn admit_replacement(&self, tree: TreeId, next: u64) -> StorageResult<()> {
        let held = self.ahead.get(&tree).map_or(0, |held| held.through);
        let local_next = self.next.max(held);
        if next < local_next {
            return Err(StorageError::PositionBehind {
                partition: tree.part.name().to_string(),
                source_next: next,
                local_next,
            });
        }
        Ok(())
    }
}

/// Pauses this node's Raft applies so a caller can read or replace a
/// partition at an exact log position.
///
/// A store's data at a moment is the state after some prefix of the log
/// only while nothing applies: entries apply at their own commit timestamp,
/// not in timestamp order, so no MVCC snapshot marks a prefix.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot pause this node's Raft applies",
    label = "not a Raft apply fence",
    note = "the Raft state machine registers its fence with `StorageEngine::register_raft_fence`"
)]
pub trait RaftApplyFence: Send + Sync {
    /// Run `work` while no Raft entry applies on this node. `work` receives
    /// where the applies stand and the last applied entry's log id as a
    /// coverage payload (empty before the first entry).
    ///
    /// Blocks; call it off the async runtime.
    ///
    /// # Errors
    ///
    /// Whatever `work` returns.
    fn with_applies_paused(
        &self,
        work: &mut dyn FnMut(&mut RaftApplyState, &[u8]) -> StorageResult<()>,
    ) -> StorageResult<()>;
}

/// Which Raft entries a partition tree of a checkpoint holds: its base and
/// markers.
#[derive(Debug)]
pub struct RaftHeld(TreeCoverage);

impl RaftHeld {
    /// Whether proposal `sub` of entry `index` is in the tree.
    #[must_use]
    pub fn holds(&self, index: u64, sub: u32) -> bool {
        self.0.contains(index, sub)
    }

    /// Every entry below this is in the tree.
    #[must_use]
    pub fn base_next(&self) -> u64 {
        self.0.base().map_or(0, |(next, _)| next)
    }

    /// The tree holds nothing of this entry nor of any after it.
    #[must_use]
    pub fn next_absent(&self) -> u64 {
        self.0.next_uncovered()
    }
}

/// Where a copy of a partition stands in the Raft log: it holds every entry
/// below `next`, and `payload` is the log id of entry `next - 1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RaftPosition {
    /// One past the last entry the copy holds.
    pub next: u64,
    /// The log id of entry `next - 1`, as a coverage base carries it.
    pub payload: Vec<u8>,
}

/// A partition's replicated rows, and where they stand in the Raft log when
/// the engine they came from runs one.
#[derive(Debug)]
pub struct PartitionCopy {
    /// Every replicated row, in key order.
    pub rows: Rows,
    /// Where the rows stand; `None` from an engine without Raft.
    pub position: Option<RaftPosition>,
}

/// Keys that belong to this node rather than to the replicated data: the
/// Raft partition (vote, log metadata), in the deployment's records the
/// per-node routing and records (`meta:`) and the state machine's own
/// (`raft:`), and in a namespace's Schema tree this node's records about the
/// namespace's indexes (`meta:`). They never travel between nodes and
/// survive a partition's replacement.
#[must_use]
pub fn is_node_local(partition: Partition, key: &[u8]) -> bool {
    match partition {
        Partition::Raft => true,
        _ => node_local_prefixes(partition)
            .iter()
            .any(|prefix| key.starts_with(prefix)),
    }
}

/// The key prefixes of `partition`'s node-local rows, outside the Raft
/// partition (which is node-local whole). Records the group's state machine
/// writes are not among them ([`coordinode_core::group::GROUP_RECORD_PREFIX`]).
pub(crate) fn node_local_prefixes(partition: Partition) -> &'static [&'static [u8]] {
    match partition {
        Partition::Deployment => &[b"meta:", b"raft:"],
        Partition::Schema => &[b"meta:"],
        _ => &[],
    }
}

/// A tree a unit writes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitTree<'a> {
    /// A partition's.
    Partition(TreeId),
    /// The tree `id` of a `STORAGE COLUMNAR` table of `namespace`.
    Table {
        /// The table's namespace.
        namespace: NamespaceId,
        /// The tree's id among the namespace's tables.
        id: &'a str,
    },
}

impl UnitTree<'_> {
    /// The partition whose tree it is; `None` for a table's.
    #[must_use]
    pub fn partition(&self) -> Option<Partition> {
        match self {
            Self::Partition(tree) => Some(tree.part),
            Self::Table { .. } => None,
        }
    }
}

impl From<TreeId> for UnitTree<'_> {
    fn from(tree: TreeId) -> Self {
        Self::Partition(tree)
    }
}

impl PartialEq<TreeId> for UnitTree<'_> {
    fn eq(&self, other: &TreeId) -> bool {
        matches!(self, Self::Partition(tree) if tree == other)
    }
}

/// The tree mutation `m` writes, under the namespace marker `namespace`:
/// a deployment partition's tree is the system set's, any other the
/// namespace's. `None` for a marker, which writes nothing and is kept
/// whatever is skipped, and for a namespace partition's write no marker
/// names, which no tree skips.
fn tree_of(m: &Mutation, namespace: Option<NamespaceId>) -> Option<UnitTree<'_>> {
    let part = match m {
        Mutation::Put { partition, .. }
        | Mutation::Delete { partition, .. }
        | Mutation::Merge { partition, .. }
        | Mutation::RemoveRange { partition, .. } => Partition::from(*partition),
        // A command's effects are records of the partition it names.
        Mutation::Command(command) => Partition::from(command.partition()),
        Mutation::Operation(_) => Partition::Deployment,
        // Resolved before the apply; its entries are index records.
        Mutation::Derive(_) => Partition::Idx,
        // Writes nothing; it goes with the node rows it describes.
        Mutation::Effects(_) => Partition::Node,
        Mutation::TableRow { tree, .. } => {
            return namespace.map(|namespace| UnitTree::Table {
                namespace,
                id: tree,
            });
        }
        // Authorized and left out before the unit applies.
        Mutation::Namespace(_) | Mutation::Actor(_) => return None,
    };
    let tree = if part.is_deployment() {
        TreeId::system(part)
    } else {
        TreeId::namespace(namespace?, part)
    };
    Some(tree.into())
}

/// A tree of a dropped table, by the stamp it was found with.
#[cfg(feature = "columnar")]
struct LeftTable {
    registry: std::sync::Arc<crate::columnar::ColumnarTableRegistry>,
    tree: String,
    stamp: u64,
}

/// Fold every Raft entry below `next` into the base of a table's `tree`,
/// which one further along keeps.
#[cfg(feature = "columnar")]
fn fold_table(
    tree: &lsm_tree::AnyTree,
    next: u64,
    payload: &[u8],
    at: lsm_tree::SeqNo,
) -> StorageResult<()> {
    let held = TreeCoverage::read(tree, Domain::Raft)?;
    if held.base().is_none_or(|(base, _)| base < next) {
        let below = held.marked_below(next);
        coverage::write_table_fold(tree, Domain::Raft, next, payload, below, at);
    }
    Ok(())
}

/// Add to `coverage`, which has every partition's tree, the records of the
/// tables of `deployment` that `listed` names.
#[cfg(feature = "columnar")]
fn read_tables(
    deployment: &Deployment,
    listed: &super::namespace_gates::JournalTargets,
    coverage: &mut RaftCoverage,
) -> StorageResult<()> {
    let mut unbound = Vec::new();
    for (&namespace, registry) in &listed.tables {
        for id in registry.table_ids() {
            // Dropped since it was listed.
            let Some(tree) = registry.get(&id) else {
                continue;
            };
            let held = none_if_owed(TreeCoverage::read(&tree, Domain::Raft), || {
                deployment.owes_table(namespace, &id)
            })?;
            // One owed a rebuild stays unbound: the others say nothing of the
            // rows it may lack.
            if !held.has_record() && !deployment.owes_table(namespace, &id)? {
                unbound.push((namespace, id.clone()));
            }
            coverage
                .tables
                .entry(namespace)
                .or_default()
                .insert(id, held);
        }
    }
    let Some((next, payload)) = coverage
        .resume_point()
        .map(|(next, payload)| (next, payload.to_vec()))
    else {
        return Ok(());
    };
    for (namespace, id) in unbound {
        let held = coverage
            .tables
            .get_mut(&namespace)
            .and_then(|of| of.get_mut(&id));
        if let Some(held) = held {
            held.place(next, payload.clone());
            coverage.placed_tables.push((namespace, id));
        }
    }
    Ok(())
}

/// What every tree records of the Raft entries it holds, read when the
/// state machine opens.
#[derive(Debug)]
pub struct RaftCoverage {
    /// Each tree's record; one without a base of its own stands at the bound
    /// something else proves for it, if anything does.
    trees: HashMap<TreeId, TreeCoverage>,
    /// The trees standing at such a bound.
    placed: Vec<TreeId>,
    /// Those of them whose namespace was, or may have been, opened at the
    /// bound: they are whole only while the log still holds every entry from
    /// there on.
    opened: Vec<TreeId>,
    /// The trees without a base nothing proves a bound for: never written,
    /// or lost. One owed a rebuild is not among them, its repair answers for
    /// it; nor is the log's own tree, whose records have a second copy.
    unproved: Vec<TreeId>,
    /// The record of each `STORAGE COLUMNAR` table's tree. One without a base
    /// of its own stands at the resume point of the others: a table's tree
    /// takes its base when it is made, before a row can reach it, so it has
    /// none only when it was cut short there, and is empty, or was made
    /// before the store applied a group's log.
    tables: HashMap<NamespaceId, HashMap<String, TreeCoverage>>,
    /// The tables standing there.
    #[cfg(feature = "columnar")]
    placed_tables: Vec<(NamespaceId, String)>,
}

impl RaftCoverage {
    /// Whether any tree carries a Raft coverage record. A store that applied
    /// Raft entries without one was written by a release that predates apply
    /// coverage.
    #[must_use]
    pub fn has_record(&self) -> bool {
        self.trees.values().any(TreeCoverage::has_record)
    }

    /// Whether proposal `sub` of log entry `index` is physically in `tree`.
    #[must_use]
    pub fn holds<'t>(&self, tree: impl Into<UnitTree<'t>>, index: u64, sub: u32) -> bool {
        let held = match tree.into() {
            UnitTree::Partition(tree) => self.trees.get(&tree),
            UnitTree::Table { namespace, id } => {
                self.tables.get(&namespace).and_then(|of| of.get(id))
            }
        };
        held.is_some_and(|c| c.contains(index, sub))
    }

    /// The records of every tree, the tables' among them.
    fn records(&self) -> impl Iterator<Item = &TreeCoverage> {
        let tables = self.tables.values().flat_map(HashMap::values);
        self.trees.values().chain(tables)
    }

    /// The lowest base across the trees with the payload written beside it:
    /// every entry below it is in every tree, so the state machine resumes
    /// there. The start of the log while a tree has no bound anything proves:
    /// it may lack any entry. `None` when no tree carries a record.
    #[must_use]
    pub fn resume_point(&self) -> Option<(u64, &[u8])> {
        if self.has_record() && !self.unproved.is_empty() {
            return Some((0, &[]));
        }
        self.records()
            .filter_map(TreeCoverage::base)
            .min_by_key(|(next, _)| *next)
    }

    /// A tree nothing shows to hold what a log purged through entry `purged`
    /// no longer does, with the first entry it may lack. `None` when every
    /// tree is shown to, or is owed a rebuild.
    #[must_use]
    pub fn lacking(&self, purged: u64) -> Option<(TreeId, u64)> {
        let opened = self
            .opened
            .iter()
            .filter_map(|&tree| Some((tree, self.base_of(tree)?)))
            .filter(|(_, next)| *next <= purged);
        self.unproved
            .iter()
            .map(|&tree| (tree, 0))
            .chain(opened)
            .min()
    }

    /// One past the entries `tree` holds all of, `None` when it records no
    /// base.
    #[must_use]
    pub fn base_of(&self, tree: TreeId) -> Option<u64> {
        self.trees
            .get(&tree)
            .and_then(TreeCoverage::base)
            .map(|(next, _)| next)
    }

    /// One past the last entry `tree` records any of; `0` for none.
    #[must_use]
    pub fn held_through(&self, tree: TreeId) -> u64 {
        self.trees
            .get(&tree)
            .map_or(0, TreeCoverage::next_uncovered)
    }

    /// Every partition's tree the record was read from.
    pub fn trees(&self) -> impl Iterator<Item = TreeId> + '_ {
        self.trees.keys().copied()
    }

    /// One past the highest entry any tree records: from there on, no tree
    /// holds anything the state machine has to skip.
    #[must_use]
    pub fn skip_until(&self) -> u64 {
        self.records()
            .map(TreeCoverage::next_uncovered)
            .max()
            .unwrap_or(0)
    }

    /// Whether one of `tables` stands at or below entry `purged`, or does not
    /// tell where it stands.
    fn any_table_behind(&self, tables: &[(NamespaceId, String)], purged: u64) -> bool {
        tables.iter().any(|(namespace, id)| {
            let held = self.tables.get(namespace).and_then(|of| of.get(id));
            held.is_some_and(|held| held.base().is_none_or(|(next, _)| next <= purged))
        })
    }
}

impl Deployment {
    /// Let the trees replaced since the last call serve the views this
    /// member's log settles, once the applies stand at `next`; returns at
    /// once when none waits for that. Call with the applies paused.
    ///
    /// A tree replaced whole (a partition's or a columnar table's of an
    /// installed snapshot, a peer's copy) refuses every view up to the moment
    /// it was replaced, by this member's clock.
    /// The group's closed bound can stay below that moment for as long as
    /// nobody writes, and no view would be served until then. A tree that
    /// holds exactly the entries below `next` holds one state for every view
    /// above their last commit and at or above the closed bound: its floor
    /// comes down to that. One that holds later entries is left until the
    /// applies reach them, and no view is settled meanwhile.
    ///
    /// # Errors
    ///
    /// A coverage record cannot be read, or a floor cannot be persisted.
    pub fn serve_replaced_trees(&self, next: u64) -> StorageResult<()> {
        if self.has_trees_to_serve(next) {
            self.settle_trees(next)?;
        }
        Ok(())
    }

    /// Whether [`Self::serve_replaced_trees`] at `next` has anything to do.
    /// One load: asked with every applied entry, before any work that may
    /// block.
    #[inline]
    pub fn has_trees_to_serve(&self, next: u64) -> bool {
        let owed_at = self
            .trees_owed_at
            .load(std::sync::atomic::Ordering::Acquire);
        // The sentinels, of nothing owed and of a rebuild waited for, are past
        // every position.
        next >= owed_at && owed_at != u64::MAX
    }

    /// Have the next applied entry look again at the trees waiting for a
    /// rebuild: one of them may be owed nothing any more.
    pub(super) fn reconsider_owed_rebuilds(&self) {
        use std::sync::atomic::Ordering;
        // Any other value already says when to look, or that nothing waits.
        let waited = self.trees_owed_at.compare_exchange(
            AWAITS_REBUILD,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        if waited.is_ok() {
            tracing::debug!("the owed rebuilds are looked at again with the next entry");
        }
    }

    /// [`Self::serve_replaced_trees`] when a state machine opens over the
    /// store at `next`: the trees themselves record which of them a crash
    /// left replaced and not served.
    ///
    /// # Errors
    ///
    /// As [`Self::serve_replaced_trees`].
    pub fn serve_reopened_trees(&self, next: u64) -> StorageResult<()> {
        self.settle_trees(next)
    }

    /// Bring down the floors of the replaced trees, columnar tables' among
    /// them, and settle the closed bound, or note from which position that can
    /// be done.
    ///
    /// Only a tree that records its replacement is touched, and only while
    /// its floor is the one the replacement left: a floor the collection of
    /// history raised since is never lowered.
    ///
    /// A tree still owed a rebuild keeps its floor and its record: what it
    /// holds is not proved whole, however far its log record reaches. No view
    /// is settled until that rebuild, and nothing is asked again before it.
    fn settle_trees(&self, next: u64) -> StorageResult<()> {
        use lsm_tree::AbstractTree as _;
        use std::sync::atomic::Ordering;

        let closed = self.closure_frontier();
        let mut owed_at = u64::MAX;
        if closed == 0 || self.ledger_owed.load(Ordering::Acquire) {
            // Nothing says yet which commits the trees hold: a store's own
            // data from before its group is above every entry's.
            owed_at = 0;
        } else {
            // Timestamps, far below the top of their domain.
            let past_last_commit = self.raft_effects_ceiling.load(Ordering::Acquire) + 1;
            let whole_at = closed.max(past_last_commit);
            // One past the last entry `tree` holds, for one still ahead.
            let settle = |tree: &lsm_tree::AnyTree| -> StorageResult<Option<u64>> {
                let Some(left) = coverage::replaced_floor(tree)? else {
                    return Ok(None);
                };
                let holds_to = TreeCoverage::read(tree, Domain::Raft)?.next_uncovered();
                if holds_to > next {
                    return Ok(Some(holds_to));
                }
                if tree.retention_floor() == left && left >= whole_at {
                    tree.lower_retention_floor(whole_at - 1)?;
                }
                // After the floor: a crash between the two finds the record
                // beside another floor, and only drops it.
                coverage::clear_replaced(tree, self.next_seqno());
                Ok(None)
            };
            let mut ahead = None;
            // One owed a rebuild stays as it is: the rebuild installs it anew
            // and serves it then.
            let owed = self.unproved_content()?;
            for (id, tree) in self.coordinator.trees() {
                if owed.trees.contains(&id) {
                    continue;
                }
                // The log's own tree is not among them, and may be damaged.
                let holds_to =
                    none_if_owed(settle(&tree), || Ok(self.owed_trees()?.contains(&id)))?;
                ahead = ahead.max(holds_to);
            }
            #[cfg(feature = "columnar")]
            {
                let mut settled = Ok(());
                self.for_each_table(|namespace, id, tree| {
                    if settled.is_ok() && !owed.has_table(namespace, id) {
                        settled = settle(tree).map(|holds_to| ahead = ahead.max(holds_to));
                    }
                });
                settled?;
            }
            if self.any_served(&owed)? {
                owed_at = AWAITS_REBUILD;
            } else if let Some(holds_to) = ahead {
                owed_at = holds_to;
            }
        }
        self.trees_owed_at.store(owed_at, Ordering::Release);
        self.settle_view();
        Ok(())
    }

    /// Read the Raft coverage record of every tree that may hold an entry no
    /// table on disk does: the open ones and those being closed for being
    /// idle, the `STORAGE COLUMNAR` tables' among them. A partition's tree
    /// without a base takes the one its namespace's history proves; the bases
    /// of the trees beside it say nothing of what it holds.
    ///
    /// # Errors
    ///
    /// A tree read failure, a malformed record, or a damaged one of a tree no
    /// rebuild is owed.
    pub fn raft_coverage(&self) -> StorageResult<RaftCoverage> {
        // The deployment's trees are read before the namespaces are listed: a
        // set not listed takes its bound after that, so at or past theirs.
        let system: Vec<_> = self.coordinator.sets().system().iter().collect();
        let mut coverage = RaftCoverage {
            trees: HashMap::with_capacity(system.len()),
            placed: Vec::new(),
            opened: Vec::new(),
            unproved: Vec::new(),
            tables: HashMap::new(),
            #[cfg(feature = "columnar")]
            placed_tables: Vec::new(),
        };
        let mut unbound = Vec::new();
        for (id, tree) in system {
            let held = none_if_owed(TreeCoverage::read(tree, Domain::Raft), || {
                Ok(self.owed_trees()?.contains(&id))
            })?;
            if !held.has_record() && id.part != Partition::Raft {
                unbound.push(id);
            }
            coverage.trees.insert(id, held);
        }
        let listed = {
            let _published = self.first_openings();
            self.journal_targets()
        };
        for (id, tree) in &listed.trees {
            if !matches!(id.scope, Scope::Namespace(_)) {
                continue;
            }
            let held = none_if_owed(TreeCoverage::read(tree, Domain::Raft), || {
                Ok(self.owed_trees()?.contains(id))
            })?;
            if !held.has_record() && id.part != Partition::Raft {
                unbound.push(*id);
            }
            coverage.trees.insert(*id, held);
        }
        // Every tree is bound but one whose store stopped before a flush
        // took its base, or one lost.
        if !unbound.is_empty() {
            self.place_unbound(&mut coverage, unbound)?;
        }
        #[cfg(feature = "columnar")]
        read_tables(self, &listed, &mut coverage)?;
        Ok(coverage)
    }

    /// Give each tree of `unbound` the bound its namespace's history proves.
    fn place_unbound(
        &self,
        coverage: &mut RaftCoverage,
        unbound: Vec<TreeId>,
    ) -> StorageResult<()> {
        let records = self.system_tree(Partition::Deployment)?;
        let owed = self.owed_trees()?;
        let unused = self.unused_bound(&owed)?;
        let replacing = owed.contains(&TreeId::system(Partition::Deployment));
        for id in unbound {
            if owed.contains(&id) {
                continue;
            }
            let bound = match id.scope {
                Scope::Namespace(namespace) => match Opening::read(records, namespace)? {
                    Some(Opening::Never) => {
                        // The bound the replacement kept is as old as its
                        // start: a namespace may have been opened since, its
                        // record not on disk.
                        if replacing && unused.is_some() {
                            coverage.opened.push(id);
                        }
                        unused.clone()
                    }
                    // Written once and never changed after, so an older
                    // catalog cannot show another; the entries from there on
                    // have to be in the log for it to prove anything.
                    Some(Opening::At { next, payload }) => {
                        coverage.opened.push(id);
                        Some((next, payload))
                    }
                    // Made by an entry past what the catalog holds, which
                    // the log still does.
                    None if !replacing && !namespace_open::known_at(records, namespace)? => {
                        unused.clone()
                    }
                    None => None,
                },
                _ => None,
            };
            match (bound, coverage.trees.get_mut(&id)) {
                (Some((next, payload)), Some(held)) => {
                    held.place(next, payload);
                    coverage.placed.push(id);
                }
                _ => coverage.unproved.push(id),
            }
        }
        Ok(())
    }

    /// The trees that may lack rows: those owed a rebuild and those the
    /// store's open repaired with a loss.
    pub(super) fn owed_trees(&self) -> StorageResult<Vec<TreeId>> {
        let mut owed = super::read_rebuild_intents(&self.data_dir)?.trees;
        owed.extend(self.owed_open_repairs().iter().map(|repair| repair.tree));
        Ok(owed)
    }

    /// The trees and tables whose content no completed rebuild or install
    /// proves whole: [`Self::owed_trees`] and the tables owed the same. The
    /// consensus log's own tree is not among them: no view reads it, and its
    /// records have a second copy.
    fn unproved_content(&self) -> StorageResult<super::RebuildIntents> {
        let mut owed = super::read_rebuild_intents(&self.data_dir)?;
        owed.trees
            .extend(self.owed_open_repairs().iter().map(|repair| repair.tree));
        owed.trees.retain(|id| id.part != Partition::Raft);
        owed.tables.extend(self.lossy_tables());
        Ok(owed)
    }

    /// Whether a view of the store could read any of `owed`: a dropped
    /// namespace's trees and a dropped table's are read by none.
    ///
    /// # Errors
    ///
    /// The deployment's records cannot be read.
    fn any_served(&self, owed: &super::RebuildIntents) -> StorageResult<bool> {
        // Asked first: which namespaces live is told by one of these trees.
        if owed.trees.iter().any(|id| id.scope == Scope::System) {
            return Ok(true);
        }
        for &id in &owed.trees {
            if self.serves_tree(id)? {
                return Ok(true);
            }
        }
        #[cfg(feature = "columnar")]
        for (namespace, id) in &owed.tables {
            // The set of a namespace closed for being idle is not asked.
            let dropped = self.coordinator.sets().namespace(*namespace).is_some()
                && self.table_tree(*namespace, id).is_none();
            if !dropped && self.serves_tree(TreeId::namespace(*namespace, Partition::Schema))? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether the table whose tree is `id` in `namespace` may lack rows: it is
    /// owed a rebuild, or the store's open repaired it with a loss.
    #[cfg(feature = "columnar")]
    fn owes_table(&self, namespace: NamespaceId, id: &str) -> StorageResult<bool> {
        let mut owed = super::read_rebuild_intents(&self.data_dir)?.tables;
        owed.extend(self.lossy_tables());
        Ok(owed
            .iter()
            .any(|(of, table)| *of == namespace && table == id))
    }

    /// Whether every tree of `coverage` standing at or below entry `purged` is
    /// one its closed namespace left there whole: no tree or table lost rows
    /// in the open's repair, and none behind is the deployment's own, owed a
    /// rebuild, or beside a table that is. No table behind is owed one.
    ///
    /// # Errors
    ///
    /// The record of the owed rebuilds cannot be read.
    pub fn stands_whole_behind(&self, coverage: &RaftCoverage, purged: u64) -> StorageResult<bool> {
        if !self.owed_open_repairs().is_empty() || !self.lossy_tables().is_empty() {
            return Ok(false);
        }
        let owed = super::read_rebuild_intents(&self.data_dir)?;
        if coverage.any_table_behind(&owed.tables, purged) {
            return Ok(false);
        }
        let mut behind = coverage
            .trees()
            .filter(|&tree| coverage.base_of(tree).is_some_and(|base| base <= purged));
        Ok(!behind.any(|tree| match tree.scope {
            Scope::Namespace(namespace) => {
                owed.trees.contains(&tree) || owed.tables.iter().any(|(of, _)| *of == namespace)
            }
            _ => true,
        }))
    }

    /// The bound of trees the catalog shows no entry has written to yet, with
    /// its payload: the lowest base of the deployment's own trees. The applies
    /// stand at or past it, also while a tree installed from a peer is ahead
    /// of them. While the catalog is being replaced it is the one its intent
    /// kept from before, when the catalog was whole. `None` when the catalog
    /// itself may lack rows, by `owed` or for want of a base: it then shows
    /// nothing of any other tree.
    pub(super) fn unused_bound(&self, owed: &[TreeId]) -> StorageResult<Option<(u64, Vec<u8>)>> {
        let id = TreeId::system(Partition::Deployment);
        if owed.contains(&id) {
            // What a salvage lost can be the record of a first opening: the
            // one before it, still there, says nothing.
            if self
                .open_repairs
                .iter()
                .any(|repair| repair.tree == id && repair.is_lossy())
            {
                return Ok(None);
            }
            let intent = super::read_intent_rows(&self.data_dir, id)?.unwrap_or_default();
            return coverage::rebuild_bound(&intent);
        }
        let records = self.system_tree(Partition::Deployment)?;
        if coverage::read_base(records, Domain::Raft)?.is_none() {
            return Ok(None);
        }
        // A catalog replaced ahead of the applies stands past entries the
        // namespaces' trees lack; where the applies stood is then known from
        // the log's own tree alone, which an install binds last.
        let log = self.system_tree(Partition::Raft)?;
        if coverage::replaced_floor(records)?.is_some()
            && coverage::read_base(log, Domain::Raft)?.is_none()
        {
            return Ok(None);
        }
        let mut lowest: Option<(u64, Vec<u8>)> = None;
        for (_, tree) in self.coordinator.sets().system().iter() {
            if let Some(base) = coverage::read_base(tree, Domain::Raft)?
                && lowest.as_ref().is_none_or(|(next, _)| base.0 < *next)
            {
                lowest = Some(base);
            }
        }
        Ok(lowest)
    }

    /// Record in the trees themselves the bounds `coverage` found for those
    /// without a base, and in the catalog that the namespaces open now are:
    /// the entries applied from here on may write to any of them. Each
    /// namespace is recorded at the lowest bound of its own trees, the start
    /// of the log when one of them has none. Call as the applies resume,
    /// before the first one.
    ///
    /// # Errors
    ///
    /// A record cannot be read, or a tree is not open.
    pub fn bind_unfolded_trees(&self, coverage: &RaftCoverage) -> StorageResult<()> {
        #[cfg(feature = "columnar")]
        if let Some((next, payload)) = coverage.resume_point() {
            self.note_raft_bound(next, payload);
            let at = self.next_seqno();
            for (namespace, id) in &coverage.placed_tables {
                if let Some(tree) = self.table_tree(*namespace, id) {
                    coverage::write_table_fold(&tree, Domain::Raft, next, payload, [], at);
                }
            }
        }
        let records = self.system_tree(Partition::Deployment)?;
        let mut opened = false;
        for namespace in self.coordinator.sets().namespace_ids() {
            if Opening::read(records, namespace)? == Some(Opening::Never) {
                opened = true;
                let (next, payload) = Partition::all()
                    .iter()
                    .filter(|part| !part.is_deployment())
                    .map(|&part| {
                        let held = coverage.trees.get(&TreeId::namespace(namespace, part));
                        held.and_then(TreeCoverage::base).unwrap_or((0, &[]))
                    })
                    .min_by_key(|(next, _)| *next)
                    .unwrap_or((0, &[]));
                let payload = payload.to_vec();
                Opening::At { next, payload }.write(records, namespace, self.next_seqno());
            }
        }
        for &id in coverage.placed.iter().chain(&coverage.unproved) {
            let (next, payload) = coverage
                .trees
                .get(&id)
                .and_then(TreeCoverage::base)
                .unwrap_or((0, &[]));
            let tree = self.tree_of(id)?;
            coverage::write_fold(&tree, Domain::Raft, next, next, payload, self.next_seqno());
        }
        if opened {
            self.persist_openings(records)?;
        }
        Ok(())
    }

    /// Put the record of a first opening on disk when nothing else will
    /// before the log is purged. A purge waits for every tree's bound to be on
    /// disk, and `records` takes its bound after the record, so the record is
    /// there first; one replaced ahead of the applies has its bound on disk
    /// already.
    fn persist_openings(&self, records: &lsm_tree::AnyTree) -> StorageResult<()> {
        if coverage::replaced_floor(records)?.is_none() {
            return Ok(());
        }
        self.write_out(TreeId::system(Partition::Deployment), records)
    }

    /// Publish `set`, just opened in `turn`. When an entry of the group's log
    /// created its namespace and nothing opened it since, its trees are bound
    /// first: being empty, they hold every entry the applies stand past. With
    /// a catalog that may lack rows nothing shows they are, and they are bound
    /// to the start of the log until a fold binds them.
    pub(super) fn publish_opened(
        &self,
        namespace: NamespaceId,
        set: SetTrees,
        turn: &mut Turn<'_>,
    ) -> StorageResult<Arc<SetTrees>> {
        let records = self.system_tree(Partition::Deployment)?;
        if Opening::read(records, namespace)? != Some(Opening::Never) {
            return turn.publish(Arc::new(set));
        }
        let _unlisted = self.first_openings();
        let (next, payload) = self.unused_bound(&self.owed_trees()?)?.unwrap_or_default();
        let at = self.next_seqno();
        for (_, tree) in set.iter() {
            coverage::write_fold(tree, Domain::Raft, next, next, &payload, at);
        }
        Opening::At { next, payload }.write(records, namespace, at);
        self.coordinator.flush_trigger().wrote_unmeasured();
        let recorded = self.persist_openings(records);
        #[cfg(test)]
        if let Some(hook) = BEFORE_FIRST_PUBLISH.with(|hook| hook.borrow_mut().take()) {
            hook();
        }
        let published = recorded.and_then(|()| turn.publish(Arc::new(set)));
        // Nothing wrote to its trees. A namespace dropped meanwhile has no
        // record any more; a drop this turn did not see yet removes the one
        // put back when the turn ends.
        if published
            .as_ref()
            .is_err_and(|e| !matches!(e, StorageError::UnknownNamespace { .. }))
        {
            Opening::Never.write(records, namespace, self.next_seqno());
        }
        published
    }

    /// Remove what is recorded of the trees of namespace `namespace`, dropped:
    /// an open overtaken by the drop may have written it again after the unit
    /// that dropped the namespace removed it. Call once no open of the
    /// namespace can follow.
    pub(super) fn forget_opening(&self, namespace: NamespaceId) {
        let forgotten = self.system_tree(Partition::Deployment).and_then(|records| {
            if Opening::read(records, namespace)?.is_some() {
                records.remove(coverage::opening_key(namespace), self.next_seqno());
                self.coordinator.flush_trigger().wrote_unmeasured();
            }
            Ok(())
        });
        if let Err(e) = forgotten {
            // Its trees are never opened again: nothing reads the record.
            tracing::warn!(%namespace, error = %e, "the record of a dropped namespace's trees stays");
        }
    }

    /// What a replacement of the catalog by one that names `named` changes in
    /// the record of opened namespaces, in a member whose state machine runs:
    /// a record for each live namespace only it holds, and the keys of the
    /// records of those it shows dropped. A namespace whose trees this store
    /// does not have was never opened here, for the store's open opens every
    /// namespace of its catalog; without a record it could not be told from
    /// one lost. One it does not name keeps its record: a copy older than its
    /// creation lacks it, and the log brings it again.
    pub(super) fn openings_changed_by(
        &self,
        named: &[(NamespaceId, NamespaceState)],
    ) -> StorageResult<(Rows, Vec<[u8; 12]>)> {
        let (mut unopened, mut dropped) = (Rows::new(), Vec::new());
        if self.raft_fence().is_none() {
            return Ok((unopened, dropped));
        }
        let records = self.system_tree(Partition::Deployment)?;
        for &(namespace, state) in named {
            if state == NamespaceState::Dropping {
                dropped.push(coverage::opening_key(namespace));
            } else if !self.holds_trees_of(namespace)
                && Opening::read(records, namespace)?.is_none()
            {
                unopened.push((
                    coverage::opening_key(namespace).to_vec(),
                    Opening::Never.encode(),
                ));
            }
        }
        Ok((unopened, dropped))
    }

    /// What a unit deciding to `effects` records of the trees of a namespace
    /// it creates or drops, for the batch that writes the effects: recorded
    /// apart, a crash could keep the namespace and lose the record.
    pub(super) fn opening_effects(&self, effects: &[Mutation]) -> StorageResult<Option<Mutation>> {
        use coordinode_core::namespace::{
            NAMESPACE_ALLOCATOR_KEY, NamespaceRecord, decode_namespace_record_key,
        };
        use coordinode_core::txn::proposal::PartitionId;

        let puts = || {
            effects.iter().filter_map(|effect| match effect {
                Mutation::Put {
                    partition: PartitionId::Deployment,
                    key,
                    value,
                } => Some((key.as_slice(), value.as_slice())),
                _ => None,
            })
        };
        // One command decides per unit, so at most one namespace is named.
        let Some((namespace, value)) = puts().find_map(|(key, value)| {
            Some((
                decode_namespace_record_key(key)?,
                NamespaceRecord::decode(value)?,
            ))
        }) else {
            return Ok(None);
        };
        if value.state == NamespaceState::Dropping {
            return Ok(Some(Mutation::Delete {
                partition: PartitionId::Deployment,
                key: coverage::opening_key(namespace).to_vec(),
            }));
        }
        // A creation hands an id out; a change of a namespace's settings
        // writes the same record and proves nothing of its trees.
        if !puts().any(|(key, _)| key == NAMESPACE_ALLOCATOR_KEY) {
            return Ok(None);
        }
        let records = self.system_tree(Partition::Deployment)?;
        // Decided again over a catalog rebuilt from a copy older than the
        // namespace: what is recorded of its trees since stands.
        if Opening::read(records, namespace)?.is_some() {
            return Ok(None);
        }
        let opening = if !self.holds_trees_of(namespace) {
            Opening::Never
        } else if coverage::read_base(records, Domain::Raft)?.is_some() {
            // The entry creating it is replayed over trees it left before a
            // crash: at or past the bound of the catalog that lacks it.
            let (next, payload) = self.unused_bound(&self.owed_trees()?)?.unwrap_or_default();
            Opening::At { next, payload }
        } else {
            // The catalog is being rebuilt under trees in use, and no bound
            // is known they were empty at.
            return Ok(None);
        };
        Ok(Some(Mutation::Put {
            partition: PartitionId::Deployment,
            key: coverage::opening_key(namespace).to_vec(),
            value: opening.encode(),
        }))
    }

    /// Apply proposal `sub` of log entry `index` as a repeat of a proposal
    /// already applied: none of its operations, only the mark that tells raw
    /// readers of the log the unit took no effect, with its coverage marker,
    /// unless `skip` says the tree holding marks already has it.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::apply_raft_proposal`].
    pub fn apply_raft_repeat(
        &self,
        commit_ts: u64,
        index: u64,
        sub: u32,
        skip: impl Fn(UnitTree<'_>) -> bool,
    ) -> StorageResult<()> {
        let at = coordinode_core::txn::operation::LogPosition { index, sub };
        // Empty, as an operation binding's refusal: no principal's grants
        // refused it.
        let mark = [Mutation::Put {
            partition: coordinode_core::txn::proposal::PartitionId::Deployment,
            key: crate::engine::operations::skipped_unit_key(at),
            value: Vec::new(),
        }];
        self.apply_raft_proposal(&mark, commit_ts, index, sub, skip)
            .map(|_| ())
    }

    /// Apply proposal `sub` of log entry `index` at `commit_ts`, with its
    /// coverage marker, into every tree the proposal touches except those
    /// `skip` says already hold it. Returns how many mutations landed.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::apply_proposal_at`].
    pub fn apply_raft_proposal(
        &self,
        mutations: &[Mutation],
        commit_ts: u64,
        index: u64,
        sub: u32,
        skip: impl Fn(UnitTree<'_>) -> bool,
    ) -> StorageResult<usize> {
        self.apply_raft_unit(mutations, commit_ts, index, sub, skip)
            .map(|applied| applied.landed)
    }

    /// [`Self::apply_raft_proposal`], answering also why the unit took no
    /// effect when its namespace was dropped ahead of it.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::apply_proposal_at`].
    pub fn apply_raft_unit(
        &self,
        mutations: &[Mutation],
        commit_ts: u64,
        index: u64,
        sub: u32,
        skip: impl Fn(UnitTree<'_>) -> bool,
    ) -> StorageResult<RaftApplied> {
        let mark = Mark {
            domain: Domain::Raft,
            index,
            sub,
        };
        let at = coordinode_core::txn::operation::LogPosition { index, sub };
        // A unit acting for a principal is checked against the grants the
        // log has produced up to it, the check and the apply holding off
        // grant changes together. A refused unit applies only the mark that
        // tells raw readers of the log, and its proposer, why.
        let _access = self.access_guard(mutations);
        let refusal_mark;
        let (actor, mutations) =
            match crate::engine::access::check_unit(self, mutations)?.applying() {
                Ok(applying) => applying,
                Err(refusal) => {
                    refusal_mark = [Mutation::Put {
                        partition: coordinode_core::txn::proposal::PartitionId::Deployment,
                        key: crate::engine::operations::skipped_unit_key(at),
                        value: refusal.encode(),
                    }];
                    (None, &refusal_mark[..])
                }
            };
        // A unit bound to a client operation is decided first, holding the
        // issuer's lock through the apply: the next decision about the
        // operation reads this one's record. A unit its binding refuses
        // applies only the mark that tells raw readers of the log so.
        let mut _decision = None;
        let decided;
        let mutations = match crate::engine::operations::unit_command(mutations)? {
            None => mutations,
            Some((command, rest)) => {
                _decision = Some(self.operation_decisions.lock(&command.issuer()));
                let outcome =
                    crate::engine::operations::decide(self, command, rest, commit_ts, at, actor)?;
                decided = if outcome.skipped {
                    // A refusal for the issuer's ownership tells its proposer
                    // why, as a refusal for a missing right does.
                    vec![Mutation::Put {
                        partition: coordinode_core::txn::proposal::PartitionId::Deployment,
                        key: crate::engine::operations::skipped_unit_key(at),
                        value: outcome
                            .refused
                            .as_ref()
                            .map(coordinode_core::access::AccessRefusal::encode)
                            .unwrap_or_default(),
                    }]
                } else {
                    outcome.effects
                };
                decided.as_slice()
            }
        };
        // Derive before choosing partitions: DERIVED entries are read from
        // the unit's own data effects, which a partition that already holds
        // the entry skips. A data tree ahead of the index tree must not cost
        // the index its entries.
        let resolved =
            coordinode_core::index::derive::resolve_unit(mutations, MAX_DERIVED_EFFECTS)?;
        let mutations = resolved.as_ref();
        // Which mutations a tree that already holds the entry takes none of,
        // each tree named by the namespace marker before the mutation.
        let skipped: Vec<bool> = {
            let mut namespace = None;
            mutations
                .iter()
                .map(|m| {
                    if let Mutation::Namespace(id) = m {
                        namespace = Some(*id);
                    }
                    tree_of(m, namespace).is_some_and(&skip)
                })
                .collect()
        };
        let writes = |ms: &[Mutation]| {
            ms.iter()
                .filter(|m| !matches!(m, Mutation::Namespace(_)))
                .count()
        };
        // A committed entry: a read that sees any of its writes is not ahead
        // of the ceiling, which is raised before the first lands.
        self.note_raft_effects(commit_ts);
        if skipped.iter().any(|&s| s) {
            // A tree that already holds the entry takes none of it.
            let kept: Vec<Mutation> = mutations
                .iter()
                .zip(&skipped)
                .filter(|(_, skipped)| !**skipped)
                .map(|(m, _)| m.clone())
                .collect();
            let landed = writes(&kept);
            let staged = self.applied_feed.stage(index, commit_ts, &kept);
            // A command whose tree already holds the entry is not decided
            // again: the mark its first apply left says whether it was
            // left out, so the answer stays what it was.
            let held_command = mutations
                .iter()
                .zip(&skipped)
                .any(|(m, held)| *held && matches!(m, Mutation::Command(_)));
            let recorded = if held_command {
                crate::engine::operations::unit_skip(self, at)?
            } else {
                None
            };
            let skipped = if recorded.is_some() {
                recorded
            } else if landed > 0 {
                self.apply_proposal_covered(&kept, commit_ts, Some(mark), actor)?
            } else {
                None
            };
            staged.publish();
            self.note_raft_applied(index, commit_ts);
            Ok(RaftApplied {
                landed: if skipped.is_some() { 0 } else { landed },
                skipped,
            })
        } else {
            // Staged before the write lands: a reader that sees it is told
            // the derived indexes may not hold it yet.
            let staged = self.applied_feed.stage(index, commit_ts, mutations);
            let skipped = self.apply_proposal_covered(mutations, commit_ts, Some(mark), actor)?;
            #[cfg(any(test, feature = "test-faults"))]
            self.applied_feed.pause_after_write();
            staged.publish();
            self.note_raft_applied(index, commit_ts);
            Ok(RaftApplied {
                landed: if skipped.is_some() {
                    0
                } else {
                    writes(mutations)
                },
                skipped,
            })
        }
    }

    /// Fold every Raft entry below `next` into each tree's base, removing the
    /// markers from `from` on. `payload` describes the last covered entry and
    /// comes back from [`RaftCoverage::resume_point`]. A tree `ahead` says
    /// already holds everything below `next` is left alone: its base is past
    /// `next`, and a fold would lower it. A `STORAGE COLUMNAR` table is asked
    /// itself, and one whose record cannot be read keeps its base, which
    /// holds the log for it. So does a tree or a table owed a rebuild after
    /// its content was replaced: it may lack entries applied before, and only
    /// the end of its rebuild says which it holds.
    pub fn fold_raft_coverage(
        &self,
        from: u64,
        next: u64,
        payload: &[u8],
        ahead: impl Fn(TreeId) -> bool,
    ) {
        use std::sync::atomic::Ordering;

        // Nothing is read while every tree serves.
        let owed = if self.trees_owed_at.load(Ordering::Acquire) == u64::MAX {
            super::RebuildIntents::default()
        } else {
            match self.unproved_content() {
                Ok(owed) => owed,
                Err(e) => {
                    // Every base stays, and the log with them.
                    tracing::warn!(error = %e, "the owed rebuilds cannot be read: the log coverage is not folded");
                    return;
                }
            }
        };
        // Above every marker below `next`: those proposals were applied, and
        // the oracle advanced past their commit_ts, before this call.
        let at = self.next_seqno();
        #[cfg(feature = "columnar")]
        self.note_raft_bound(next, payload);
        for (id, tree) in &self.coordinator.trees() {
            if !ahead(*id) && !owed.trees.contains(id) {
                coverage::write_fold(tree, Domain::Raft, from, next, payload, at);
            }
        }
        #[cfg(feature = "columnar")]
        self.for_each_table(|namespace, id, tree| {
            if owed.has_table(namespace, id) {
                return;
            }
            if let Err(e) = fold_table(tree, next, payload, at) {
                tracing::warn!(%namespace, table = %id, error = %e, "a table's log coverage is not folded");
            }
        });
        // A fold can land in a memtable a rotation just emptied.
        self.coordinator.flush_trigger().wrote_unmeasured();
    }

    /// Note that every tree is bound to the entries below `next`, or about to
    /// be, with the applies at or past it.
    #[cfg(feature = "columnar")]
    fn note_raft_bound(&self, next: u64, payload: &[u8]) {
        *self.raft_bound.lock() = Some(RaftPosition {
            next,
            payload: payload.to_vec(),
        });
    }

    /// The table trees of the open namespaces that the catalog, as applied,
    /// declares no table for. A tree holding entries past the last bound is
    /// not among them: a restart is still applying the log up to them, its
    /// table's declaration included.
    #[cfg(feature = "columnar")]
    fn left_tables(&self) -> StorageResult<Vec<LeftTable>> {
        let mut left = Vec::new();
        // Read before the catalog, which only moves on from it.
        let Some(bound) = self.raft_bound.lock().as_ref().map(|at| at.next) else {
            return Ok(left);
        };
        // A salvaged catalog may have lost a declaration.
        if !self.pending_rebuilds()?.is_empty() {
            return Ok(left);
        }
        for set in self.coordinator.sets().namespace_sets() {
            let (Scope::Namespace(namespace), Some(registry)) = (set.scope(), set.columnar())
            else {
                continue;
            };
            if registry.table_ids().is_empty() {
                continue;
            }
            let engine = self.engine(namespace)?;
            let trees = registry
                .left_over(|name| crate::engine::table_trees::declared_table(&engine, name))?;
            for (tree, stamp) in trees {
                let held = registry.with_live(&tree, |t| TreeCoverage::read(t, Domain::Raft));
                if let Some(held) = held.transpose()?
                    && held.next_uncovered() <= bound
                {
                    left.push(LeftTable {
                        registry: std::sync::Arc::clone(registry),
                        tree,
                        stamp,
                    });
                }
            }
        }
        Ok(left)
    }

    /// Remove `left`, the drop of whose tables is on disk. One that cannot be
    /// removed is not read, and the next call takes it.
    #[cfg(feature = "columnar")]
    fn remove_left(&self, left: Vec<LeftTable>) {
        if left.is_empty() {
            return;
        }
        // A capture of the trees sees each whole or not at all.
        let _held = self.hold_tree_set();
        for LeftTable {
            registry,
            tree,
            stamp,
        } in left
        {
            if let Err(e) = registry.remove_left(&tree, stamp) {
                tracing::warn!(%tree, error = %e, "the tree of a dropped table is left behind");
            }
        }
        // One of them may have been waiting for a rebuild.
        self.reconsider_owed_rebuilds();
    }

    /// The tree `id` of the open namespace `namespace`'s tables.
    #[cfg(feature = "columnar")]
    fn table_tree(&self, namespace: NamespaceId, id: &str) -> Option<lsm_tree::AnyTree> {
        let set = self.coordinator.sets().namespace(namespace)?;
        set.columnar()?.get(id)
    }

    /// Run `work` on the tree of every open `STORAGE COLUMNAR` table.
    #[cfg(feature = "columnar")]
    fn for_each_table(&self, mut work: impl FnMut(NamespaceId, &str, &lsm_tree::AnyTree)) {
        for set in self.coordinator.sets().namespace_sets() {
            if let (Scope::Namespace(namespace), Some(registry)) = (set.scope(), set.columnar()) {
                for id in registry.table_ids() {
                    registry.with_live(&id, |tree| work(namespace, &id, tree));
                }
            }
        }
    }

    /// Record in every open table that it holds exactly the entries below
    /// `next`, the markers below it removed. On disk when this returns, but
    /// for the devices' own caches.
    #[cfg(feature = "columnar")]
    fn bind_tables(&self, next: u64, payload: &[u8]) -> StorageResult<()> {
        self.note_raft_bound(next, payload);
        let at = self.next_seqno();
        let mut bound = Ok(());
        self.for_each_table(|_, _, tree| {
            if bound.is_ok() {
                bound = TreeCoverage::read(tree, Domain::Raft).and_then(|held| {
                    let below = held.marked_below(next);
                    coverage::write_table_fold(tree, Domain::Raft, next, payload, below, at);
                    self.flush_memtables_in_order(tree)
                });
            }
        });
        bound
    }

    /// Whether a namespace keeps `STORAGE COLUMNAR` tables on disk, which
    /// this build does not open.
    #[cfg(not(feature = "columnar"))]
    fn keeps_unopened_tables(&self) -> StorageResult<bool> {
        for namespace in namespace_open::namespaces_on_disk(&self.endpoints)? {
            for endpoint in &self.endpoints {
                let dir = endpoint
                    .path
                    .join(Scope::Namespace(namespace).dir())
                    .join(crate::engine::scope::TABLES_DIR);
                let failed = |e: std::io::Error| {
                    StorageError::Io(format!("list the tables in {}: {e}", dir.display()))
                };
                match std::fs::read_dir(&dir) {
                    Ok(mut tables) => {
                        if tables.next().transpose().map_err(failed)?.is_some() {
                            return Ok(true);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(failed(e)),
                }
            }
        }
        Ok(false)
    }

    /// Make `fence` the one that pauses this node's Raft applies, replacing
    /// any registered before (a state machine reopened over the engine).
    /// From here on a read stands on a view the log settled.
    pub fn register_raft_fence(&self, fence: Arc<dyn RaftApplyFence>) {
        *self.raft_fence.write() = Some(fence);
        self.hold_history_from(self.closure_frontier());
        self.settle_view();
    }

    /// The fence pausing this node's Raft applies, when a Raft state machine
    /// runs over the engine.
    #[must_use]
    pub fn raft_fence(&self) -> Option<Arc<dyn RaftApplyFence>> {
        self.raft_fence.read().clone()
    }
}

impl StorageEngine {
    /// Capture `partition` as it stands into `target` (which must not
    /// exist), for [`Self::copy_partition`] to read. Taken with the applies
    /// paused, the capture is the partition at the applies' position. It is
    /// no checkpoint: it holds this one tree.
    ///
    /// # Errors
    ///
    /// `target` exists or cannot be created, or the tree's checkpoint fails.
    pub fn capture_partition(&self, partition: Partition, target: &Path) -> StorageResult<()> {
        claim_checkpoint_dir(target)?;
        let tree = self.tree(partition)?;
        self.write_out(self.tree_id(partition), tree)?;
        // The tree lies in its set's directory, made here: the tree's
        // checkpoint makes only its own.
        let tree_dir = target.join(self.tree_id(partition).dir());
        if let Some(set) = tree_dir.parent() {
            std::fs::create_dir_all(set).map_err(|e| {
                StorageError::Io(format!("capture partition {}: {e}", partition.name()))
            })?;
        }
        tree.create_checkpoint(&tree_dir).map_err(|e| {
            StorageError::Io(format!("capture partition {}: {e}", partition.name()))
        })?;
        // The capture is opened as an engine directory, which names its
        // format like any other. It is a tree of this open store, whose
        // layout its own open read.
        crate::format::write_marker(
            target,
            coordinode_core::version::engine_format_version(),
            crate::format::MarkerLayout::TimelineAndImplications,
            &self.footprints,
        )
    }

    /// The capture at `dir` of this engine's tree of `partition`
    /// ([`Self::capture_partition`]), opened as the tree's set: this
    /// engine's namespace, or the deployment's own.
    ///
    /// Only that tree is in it, and it is read for its replicated rows alone:
    /// the other trees open empty and lose nothing by it, and the member's
    /// own records the tree took are in this store's journal, which stays
    /// here. So the capture is proved against no journal, as a received copy
    /// is not, and stands by the tree itself.
    ///
    /// # Errors
    ///
    /// The capture cannot be opened, or [`StorageError::CutNotReady`] when
    /// its tree is not there, which the open would make anew and empty, or
    /// opened only by a repair: what that lost is not known here.
    pub(crate) fn open_capture(&self, dir: &Path, partition: Partition) -> StorageResult<Self> {
        let id = self.tree_id(partition);
        let lost = || StorageError::CutNotReady {
            reason: format!("the capture of the {id} tree does not read as it was taken"),
        };
        let tree_dir = dir.join(id.dir());
        let there = crate::engine::footprint::holds_tree(&tree_dir).map_err(|e| {
            StorageError::Io(format!("list the capture {}: {e}", tree_dir.display()))
        })?;
        if !there {
            return Err(lost());
        }
        let config = Deployment::read_base_config(dir).disposable_on(super::default_filesystem());
        let capture = Deployment::open_read_base(&config)?;
        if capture.open_repairs.iter().any(|repair| repair.tree == id) {
            return Err(lost());
        }
        if partition.is_deployment() {
            Ok(capture.member_engine())
        } else {
            Self::bind(capture, self.namespace())
        }
    }

    /// The replicated rows of `partition` in this engine: every key but the
    /// node-local ones ([`is_node_local`]), and, of the reserved records,
    /// only the deployment tree's closure ledger, read at the same cut: the
    /// position authority a copy of the same history carries. Coverage and
    /// installation records keep their own rules. Each value is as stored,
    /// its revision stamp included, so a copy keeps every record's revision.
    ///
    /// # Errors
    ///
    /// A read failure.
    pub fn replicated_rows(&self, partition: Partition) -> StorageResult<Rows> {
        let mut rows = Rows::new();
        self.visit_replicated_rows(partition, None, |key, value| {
            rows.push((key.to_vec(), value.to_vec()));
            Ok(())
        })?;
        Ok(rows)
    }

    /// The bytes [`Self::replicated_rows`] would hold, keys and values, with
    /// one row at a time in memory.
    ///
    /// # Errors
    ///
    /// A read failure.
    pub(crate) fn replicated_bytes(&self, partition: Partition) -> StorageResult<u64> {
        // Bounded by the bytes of one tree on disk: no overflow.
        let mut bytes = 0u64;
        self.visit_replicated_rows(partition, None, |key, value| {
            bytes += (key.len() + value.len()) as u64;
            Ok(())
        })?;
        Ok(bytes)
    }

    /// Hand `visit` each of the rows [`Self::replicated_rows`] names, all
    /// read at one cut, one at a time: in key order, or, when `order` is
    /// another member's index catalog, the rows of the index tree in the
    /// order that member stores them.
    pub(super) fn visit_replicated_rows(
        &self,
        partition: Partition,
        order: Option<&crate::engine::installation::Bindings>,
        mut visit: impl FnMut(lsm_tree::UserKey, lsm_tree::UserValue) -> StorageResult<()>,
    ) -> StorageResult<()> {
        let snapshot = self.snapshot();
        if partition == Partition::Deployment {
            self.visit_closure_rows_at(snapshot, &mut visit)?;
        }
        let rows = match (order, self.installations_of(partition)) {
            (Some(theirs), Some(installations)) => {
                self.check_snapshot_retained(partition, snapshot)?;
                let bindings = installations.current();
                bindings.check_prefix_history(&[], snapshot)?;
                crate::engine::installation::scan_in_order_of(
                    partition,
                    self.tree(partition)?,
                    &bindings,
                    theirs,
                    snapshot,
                )
            }
            _ => self.snapshot_prefix_iter(&snapshot, partition, &[])?,
        };
        for guard in rows {
            let (key, value) = guard.into_stored()?;
            if !is_node_local(partition, &key) {
                visit(key, value)?;
            }
        }
        Ok(())
    }

    /// The index generations `partition` holds rows of: none outside the
    /// index tree.
    pub(super) fn generations_with_rows(
        &self,
        partition: Partition,
    ) -> StorageResult<std::collections::BTreeSet<u64>> {
        match self.installations_of(partition) {
            Some(installations) => crate::engine::installation::generations_with_entries(
                self.tree(partition)?,
                &installations.current(),
                self.snapshot(),
            ),
            None => Ok(std::collections::BTreeSet::new()),
        }
    }

    /// The replicated rows of `partition`, of this engine's namespace or the
    /// deployment's own, in the checkpoint at `checkpoint_dir`, with which
    /// Raft entries the checkpoint's tree holds.
    ///
    /// # Errors
    ///
    /// The checkpoint cannot be opened or read, or holds no such namespace
    /// ([`StorageError::UnknownNamespace`]).
    pub fn checkpoint_raft_partition(
        &self,
        checkpoint_dir: &Path,
        partition: Partition,
    ) -> StorageResult<(Rows, RaftHeld)> {
        let unusable = |why: String| {
            StorageError::Io(format!(
                "no rebuild can start from the checkpoint {checkpoint_dir:?}: {why}"
            ))
        };
        let checkpoint = self
            .checkpoint_of_group(checkpoint_dir)?
            .map_err(unusable)?;
        let id = self.tree_id(partition);
        if checkpoint.owed_open_repairs().iter().any(|r| r.tree == id) {
            return Err(unusable(format!("its {id} tree opens only with a loss")));
        }
        let ckpt = if partition.is_deployment() {
            checkpoint.member_engine()
        } else {
            checkpoint.engine(self.namespace())?
        };
        let mut coverage = checkpoint.raft_coverage()?;
        if coverage.resume_point().is_none() {
            return Err(Deployment::no_raft_position(checkpoint_dir));
        }
        let rows = ckpt.replicated_rows(partition)?;
        let held = coverage.trees.remove(&ckpt.tree_id(partition));
        Ok((rows, RaftHeld(held.unwrap_or_default())))
    }

    /// Replace `partition`'s replicated rows with `rows`, keeping its
    /// node-local ones, under a rebuild intent. On a Raft store the tree
    /// carries no Raft record until [`Self::finish_raft_rebuild`]; entries
    /// applied in between (with [`Deployment::apply_raft_proposal`]) record their
    /// markers. Call with the applies paused.
    ///
    /// The tree's content is replaced in one step: a reader finds what it
    /// held before or the rows installed, never an empty or half-filled
    /// tree, and a failure before the step leaves the tree as it was. The
    /// rows land at seqno 0, below every commit timestamp: the entries
    /// replayed or applied after the install write at their own commit
    /// timestamp, which can sit below this node's next seqno, and an
    /// installed row above them would hide them.
    ///
    /// # Errors
    ///
    /// `partition` is the node-local Raft partition, the node-local rows
    /// cannot be read, or a write fails.
    pub fn begin_partition_rebuild(
        &self,
        partition: Partition,
        rows: &Rows,
    ) -> StorageResult<PartitionRepair<'_>> {
        let mut group = self.begin_replacements(&[partition])?;
        let Some(mut taken) = group.pop() else {
            return Err(StorageError::InvalidConfig(format!(
                "no repair of {} was taken",
                partition.name()
            )));
        };
        let room = &RecordRoom::BESIDE_PROMISES;
        self.replace_tree(partition, RowsCopy::of_rows(rows), &mut taken, room)?;
        Ok(taken.repair)
    }

    /// Replace each partition of `partitions` with its rows in `copy`, a Raft
    /// snapshot standing at `next` (`payload` is the log id of entry
    /// `next - 1`), and bind every tree to that position, or to its own in
    /// `ahead` for a partition the snapshot holds further along. The rows
    /// stream from the copy into the new tables, so memory holds a row, not a
    /// partition. Every partition is under a rebuild intent from before the
    /// first is replaced until every tree's record is on disk, so a crash in
    /// between leaves an intent, never a tree that claims entries it lost. A
    /// failure leaves owed the partitions it came to; those after them stand
    /// as they were. Returns how many rows the copy gave. Call with the
    /// applies paused. What it writes, this member's records of the index
    /// copies included, may take room promised to admitted writes
    /// up to the limit: those are applied after it.
    ///
    /// # Errors
    ///
    /// The copy cannot be read, a repair of one of the partitions runs, or a
    /// write fails.
    pub fn install_raft_image(
        &self,
        partitions: &[Partition],
        copy: RowsCopy<'_>,
        next: u64,
        payload: &[u8],
        ahead: &[(TreeId, RaftPosition)],
        index_inventory: Option<&[u8]>,
    ) -> StorageResult<u64> {
        let started = std::time::Instant::now();
        // Every partition's repair is held until its tree is installed and
        // durable; a failure drops them, leaving the partitions owed.
        let mut group = self.begin_replacements(partitions)?;
        let begun = started.elapsed();
        let mut rows = 0;
        for (at, &partition) in partitions.iter().enumerate() {
            match self.replace_tree(partition, copy, &mut group[at], &RecordRoom::WITHIN_LIMIT) {
                // Rows of trees on this disk: no overflow.
                Ok(written) => rows += written,
                Err(e) => {
                    self.withdraw_replacements(group.split_off(at + 1));
                    return Err(e);
                }
            }
        }
        let rebuilt = started.elapsed();
        // Only the trees replaced here are bound to the snapshot, each to its
        // own position in `ahead` when the snapshot holds it further along:
        // the applies leave such a tree alone until they pass it, which the
        // caller raises as its floor. A tree another install replaces keeps
        // its own record, never lowered under a position it was bound to,
        // and a tree not replaced yet never claims entries it does not hold.
        // Durable before the intents go.
        let bound: Vec<(TreeId, u64, &[u8])> = partitions
            .iter()
            .map(|&partition| {
                let id = self.tree_id(partition);
                let held = ahead
                    .iter()
                    .find(|(tree, position)| *tree == id && position.next > next)
                    .map_or((next, payload), |(_, position)| {
                        (position.next, position.payload.as_slice())
                    });
                (id, held.0, held.1)
            })
            .collect();
        self.bind_raft_coverage(&bound)?;
        let bound_in = started.elapsed() - rebuilt;
        // The binding flushed every tree after its last write: nothing of
        // them is left to flush here.
        self.finish_replacements(group, index_inventory)?;
        // Whatever the store's open salvaged of them is replaced as well.
        for &partition in partitions {
            self.acknowledge_open_repair(self.tree_id(partition))?;
        }
        tracing::debug!(
            partitions = partitions.len(),
            rows,
            begin_ms = begun.as_secs_f64() * 1e3,
            rebuild_ms = (rebuilt - begun).as_secs_f64() * 1e3,
            bind_ms = bound_in.as_secs_f64() * 1e3,
            finish_ms = (started.elapsed() - rebuilt - bound_in).as_secs_f64() * 1e3,
            "installed a Raft image"
        );
        Ok(rows)
    }

    /// Before a snapshot replaces this namespace's trees, record in those a
    /// namespace closed for being idle left at an old bound that they hold
    /// every entry the applies stand past, `stood`: durable on return. While
    /// the log was purged past that bound the closed trees answered for it
    /// with their last flush; taken for a replacement, a tree has only its own
    /// record to show that a crash found it whole. A tree at the log's own
    /// bound or past it is left alone, as is one without a bound and one owed
    /// a rebuild. Call with the applies paused.
    ///
    /// # Errors
    ///
    /// A record cannot be read, or a flush fails.
    pub fn bind_idle_trees(&self, stood: &RaftPosition) -> StorageResult<()> {
        let log = self.system_tree(Partition::Raft)?;
        let Some((log_next, _)) = coverage::read_base(log, Domain::Raft)? else {
            return Ok(());
        };
        let owed = self.owed_trees()?;
        let mut behind = Vec::new();
        for &partition in Partition::all() {
            if partition.is_deployment() {
                continue;
            }
            let id = self.tree_id(partition);
            let base = coverage::read_base(self.tree(partition)?, Domain::Raft)?;
            if base.is_some_and(|(next, _)| next < log_next.min(stood.next)) && !owed.contains(&id)
            {
                behind.push((id, stood.next, stood.payload.as_slice()));
            }
        }
        if behind.is_empty() {
            return Ok(());
        }
        self.bind_raft_coverage(&behind)
    }

    /// Record that the partition `repair` rebuilt holds every entry below
    /// `next`, persist it, read it back, drop the rebuild intent and end the
    /// repair. `payload` is the log id of entry `next - 1`.
    ///
    /// # Errors
    ///
    /// [`StorageError::RebuildDamaged`] when the rebuilt tree does not read
    /// back whole; a flush or intent removal failure. The partition stays owed
    /// its rebuild either way.
    pub fn finish_raft_rebuild(
        &self,
        repair: PartitionRepair<'_>,
        next: u64,
        payload: &[u8],
    ) -> StorageResult<()> {
        let id = repair.tree;
        self.finish_replaced(repair, next, payload, || {
            self.verify_rebuilt(id, &self.tree_of(id)?, || format!("the {id} tree"))
        })
    }

    /// Record that the partition `repair` replaced holds every entry below
    /// `next` (`payload` the log id of the last one), persist it, `check` what
    /// is then on disk, drop the rebuild intent and end the repair.
    fn finish_replaced(
        &self,
        repair: PartitionRepair<'_>,
        next: u64,
        payload: &[u8],
        check: impl FnOnce() -> StorageResult<()>,
    ) -> StorageResult<()> {
        // Another store's repair is refused before anything changes here.
        self.check_repair(&repair)?;
        let id = repair.tree;
        let partition = repair.partition();
        let tree = self.tree(partition)?;
        // Written after the rebuilt data, so a persisted record implies the
        // data it covers is persisted.
        coverage::write_fold(tree, Domain::Raft, 0, next, payload, self.next_seqno());
        // A partition copy carries no inventory: every index copy in it is
        // unknown until checked here, under the repair, so no next repair's
        // transfer is taken for this one's. The Schema tree's ledger is
        // installed under the repair too.
        self.finish_rebuild_with(repair, || {
            check()?;
            self.establish_replaced(partition, None, &RecordRoom::BESIDE_PROMISES)
        })?;
        // Whatever the store's open salvaged of it is replaced as well.
        self.acknowledge_open_repair(id)?;
        // The partition was replaced wholesale, from a peer's copy or a
        // checkpoint: followers of the applies read it afresh.
        self.applied_feed.replaced(Some(id));
        Ok(())
    }

    /// Copy `partition` for another node: its replicated rows and, when a
    /// Raft state machine runs over the engine, the log position they stand
    /// at. The position is exact: the partition is captured with the applies
    /// paused, for the time a flush and a hard-link checkpoint take, and
    /// read from the capture after they resume.
    ///
    /// Blocks; call it off the async runtime.
    ///
    /// # Errors
    ///
    /// `partition` is the node-local Raft partition, or the capture or a
    /// read fails.
    pub fn copy_partition(&self, partition: Partition) -> StorageResult<PartitionCopy> {
        if partition == Partition::Raft {
            return Err(StorageError::InvalidConfig(
                "the Raft partition holds this node's vote and log metadata; \
                 it is never copied to another node"
                    .into(),
            ));
        }
        // A copy says it holds the log up to its position: one of a tree
        // owed a rebuild would hand its loss on. Another member serves it.
        let whole = || {
            let id = self.tree_id(partition);
            if self.owed_trees()?.contains(&id) {
                return Err(StorageError::CutNotReady {
                    reason: format!("the {id} tree is owed a rebuild"),
                });
            }
            Ok(())
        };
        let Some(fence) = self.raft_fence() else {
            whole()?;
            return Ok(PartitionCopy {
                rows: self.replicated_rows(partition)?,
                position: None,
            });
        };
        let dir = self.data_dir.join(PARTITION_CAPTURE_DIR).join(format!(
            "{}-{:020}",
            partition.name(),
            self.partition_captures
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        if let Some(parent) = dir.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| StorageError::Io(format!("create {parent:?}: {e}")))?;
        }
        let mut position = None;
        let copied = fence
            .with_applies_paused(&mut |applies, payload| {
                // With the applies paused, as a repair replaces a tree: one
                // that stopped half way before the capture is seen here.
                whole()?;
                self.capture_partition(partition, &dir)?;
                position = Some(RaftPosition {
                    next: applies.next(),
                    payload: payload.to_vec(),
                });
                Ok(())
            })
            .and_then(|()| {
                self.open_capture(&dir, partition)?
                    .replicated_rows(partition)
            });
        let removed = std::fs::remove_dir_all(&dir);
        let rows = copied?;
        removed.map_err(|e| StorageError::Io(format!("remove capture {dir:?}: {e}")))?;
        Ok(PartitionCopy { rows, position })
    }

    /// Install `copy`, taken from a peer: the whole of `partition` when
    /// `whole`, else a key range of it. With a Raft state machine over the
    /// engine only a whole partition installs, and the copy must stand at or
    /// past this node's applies and every entry the partition holds already;
    /// the partition then holds every entry below
    /// the copy's position, and the applies leave it alone until they pass
    /// it. Without Raft a whole copy replaces the partition and a range is
    /// written over it.
    ///
    /// A whole copy takes only the room admitted writes leave, the log going
    /// on with them meanwhile: refused for room, the partition stays owed its
    /// rebuild, and the copy may be installed again.
    ///
    /// Blocks; call it off the async runtime.
    ///
    /// # Errors
    ///
    /// [`StorageError::PositionBehind`] when the copy stands behind the
    /// applies or the partition it replaces, nothing changed; a range, or a
    /// copy without a position, for a Raft store; the
    /// errors of [`Self::begin_partition_rebuild`] and
    /// [`Self::finish_raft_rebuild`].
    pub fn install_partition(
        &self,
        partition: Partition,
        copy: &PartitionCopy,
        whole: bool,
    ) -> StorageResult<()> {
        // To the durable end of the replacement, its last tables included.
        let _beside_promises = whole.then(crate::engine::footprint::MaintenanceScope::enter);
        let Some(fence) = self.raft_fence() else {
            if whole {
                let repair = self.begin_partition_rebuild(partition, &copy.rows)?;
                return self.finish_rebuild_with(repair, || {
                    self.establish_replaced(partition, None, &RecordRoom::BESIDE_PROMISES)
                });
            }
            // The rows as the peer stores them: each keeps its revision.
            for (key, value) in &copy.rows {
                self.put_stored(partition, key, value)?;
            }
            return Ok(());
        };
        if !whole {
            return Err(StorageError::InvalidConfig(format!(
                "a key range of {} cannot replace part of a Raft-replicated partition: \
                 the partition records the log position of its whole content",
                partition.name()
            )));
        }
        let Some(position) = &copy.position else {
            return Err(StorageError::InvalidConfig(format!(
                "the copy of {} names no Raft log position, so nothing tells which \
                 entries it holds",
                partition.name()
            )));
        };
        fence.with_applies_paused(&mut |applies, _| {
            applies.admit_replacement(self.tree_id(partition), position.next)?;
            self.install_raft_partition(partition, &copy.rows, position.next, &position.payload)?;
            applies.raise_floor(self.tree_id(partition), position.next);
            self.serve_replaced_trees(applies.next())
        })
    }

    /// Replace `partition` with `rows`, a peer's copy holding every entry
    /// below `next`. Call with the applies paused and at or behind `next`.
    fn install_raft_partition(
        &self,
        partition: Partition,
        rows: &Rows,
        next: u64,
        payload: &[u8],
    ) -> StorageResult<()> {
        let repair = self.begin_partition_rebuild(partition, rows)?;
        // A copy's rows were checked as they arrived: taking one in is no
        // repair of damage, and reads nothing back.
        self.finish_replaced(repair, next, payload, || Ok(()))
    }
}

impl Deployment {
    /// Record, durably, that every tree holds the entries below `next`: what
    /// a freshly created store and a freshly installed snapshot both mean.
    /// The markers below `next` are removed.
    ///
    /// The tombstone stops at `next`. Entries applied after the reset carry
    /// the leader's commit_ts as their seqno, which on a follower whose clock
    /// runs ahead can sit below this reset's seqno; a tombstone reaching past
    /// `next` would suppress their markers (a range tombstone hides every
    /// covered key with a lower seqno) and a crash would re-apply them.
    ///
    /// # Errors
    ///
    /// A flush failure.
    pub fn reset_raft_coverage(&self, next: u64, payload: &[u8]) -> StorageResult<()> {
        let at = self.next_seqno();
        for (_, tree) in self.coordinator.trees() {
            coverage::write_fold(&tree, Domain::Raft, 0, next, payload, at);
        }
        #[cfg(feature = "columnar")]
        self.bind_tables(next, payload)?;
        self.flush_partition_trees()?;
        // A snapshot now stands in the store in place of whatever the
        // applies had built: followers of the applies read it afresh.
        self.applied_feed.replaced(None);
        self.note_field_dictionary_change();
        Ok(())
    }

    /// Record, durably, that the consensus log's own tree holds the entries
    /// below `next`. It is the one tree a snapshot carries no rows of, bound
    /// once everything the snapshot replaces is installed and bound. The
    /// `STORAGE COLUMNAR` tables came with their positions
    /// ([`StorageEngine::replace_columnar_tables`]); one made meanwhile, with
    /// the bound that stood until now, is brought to `next` before the log's
    /// tree is.
    ///
    /// # Errors
    ///
    /// A failure to read a table's record, or to flush.
    pub fn bind_raft_log_tree(&self, next: u64, payload: &[u8]) -> StorageResult<()> {
        #[cfg(feature = "columnar")]
        {
            self.note_raft_bound(next, payload);
            let at = self.next_seqno();
            let mut bound = Ok(());
            self.for_each_table(|_, _, tree| {
                if bound.is_ok() {
                    bound = fold_table(tree, next, payload, at)
                        .and_then(|()| self.flush_memtables_in_order(tree));
                }
            });
            bound?;
            self.sync_endpoint_devices()?;
        }
        self.bind_raft_coverage(&[(TreeId::system(Partition::Raft), next, payload)])
    }

    /// Record, durably, that each tree of `bound` holds the entries below
    /// its position (the payload the log id of the entry before it), the
    /// markers below it removed. Every tree's record lands at one seqno; the
    /// trees are flushed in order and the devices under them once.
    fn bind_raft_coverage(&self, bound: &[(TreeId, u64, &[u8])]) -> StorageResult<()> {
        let at = self.next_seqno();
        let mut trees = Vec::with_capacity(bound.len());
        for &(id, next, payload) in bound {
            let tree = self.tree_of(id)?;
            coverage::write_fold(&tree, Domain::Raft, 0, next, payload, at);
            trees.push((id, tree));
        }
        // Each tree's own writes reach the disk in their order; no tree's
        // record waits for another's, so the trees wait for it together.
        super::barriers_side_by_side(&trees, super::TREE_BARRIER_THREADS, |(_, tree)| {
            self.flush_memtables_in_order(tree)
        })?;
        self.sync_endpoint_devices()?;
        tracing::debug!(trees = trees.len(), "bound trees to a Raft position");
        // What these trees held is replaced: followers of the applies read
        // them afresh.
        for (id, _) in &trees {
            self.applied_feed.replaced(Some(*id));
        }
        self.note_field_dictionary_change();
        Ok(())
    }

    /// The Raft entries every tree holds on disk: every index below the
    /// returned one. Reads the lowest base first and flushes after, so the
    /// base read is on disk by the time this returns. `0` when no tree
    /// carries a record.
    ///
    /// # Errors
    ///
    /// A tree read or flush failure.
    pub fn raft_durable_floor(&self) -> StorageResult<u64> {
        let floor = self.lowest_raft_base()?;
        // Listed after the floor is read: a namespace opened in between is
        // flushed with whatever it took below the floor, and one no longer
        // listed went to its tables whole.
        // The log holds these records until this returns: they can wait for
        // room beside what the next open needs.
        let listed = self.journal_targets();
        // Told by the catalog before it goes to disk below.
        #[cfg(feature = "columnar")]
        let left = self.left_tables().unwrap_or_else(|e| {
            tracing::warn!(error = %e, "the trees of dropped tables are not looked for");
            Vec::new()
        });
        for (id, tree) in &listed.trees {
            self.persist_memtables_in_order(Some(*id), tree, true)?;
        }
        #[cfg(feature = "columnar")]
        for registry in listed.tables.values() {
            self.flush_tables(registry)?;
        }
        self.sync_endpoint_devices()?;
        #[cfg(feature = "columnar")]
        self.remove_left(left);
        // A rebuild from the latest checkpoint replays the log from what its
        // trees lack, so the log keeps that too.
        Ok(floor.min(self.raft_log_keep_from()))
    }

    /// The lowest Raft entry a tree or a rebuild from the latest checkpoint
    /// still takes from the log. Unlike [`Self::raft_durable_floor`] it
    /// flushes nothing, so a tree's record may not be on disk yet.
    ///
    /// # Errors
    ///
    /// A tree read failure.
    pub fn raft_log_needed_from(&self) -> StorageResult<u64> {
        Ok(self.lowest_raft_base()?.min(self.raft_log_keep_from()))
    }

    /// The entry every tree records holding all before; `0` when none
    /// carries a record, and in a build that does not open the `STORAGE
    /// COLUMNAR` tables the store keeps: what they lack is told by the tables
    /// alone, and the log may hold its only copy.
    fn lowest_raft_base(&self) -> StorageResult<u64> {
        #[cfg(not(feature = "columnar"))]
        if self.keeps_unopened_tables()? {
            return Ok(0);
        }
        Ok(self
            .raft_coverage()?
            .resume_point()
            .map_or(0, |(next, _)| next))
    }

    /// Where the Raft log starts for a rebuild from the latest local
    /// checkpoint ([`Self::set_raft_log_keep_from`]).
    pub fn raft_log_keep_from(&self) -> u64 {
        self.raft_log_keep_from
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Keep the Raft log from `index` on for a rebuild from the latest local
    /// checkpoint; `u64::MAX` when none needs it.
    pub fn set_raft_log_keep_from(&self, index: u64) {
        self.raft_log_keep_from
            .store(index, std::sync::atomic::Ordering::Release);
    }

    /// The group whose log orders this store's entries, as its consensus
    /// records name it.
    ///
    /// # Errors
    ///
    /// They name none, or cannot be read.
    fn recorded_group(&self) -> StorageResult<u64> {
        use coordinode_core::group::{MEMBER_KEY, MemberBinding};

        let record = self
            .system_get(Partition::Raft, MEMBER_KEY)?
            .ok_or_else(|| StorageError::Io("the store records no group of its own".to_owned()))?;
        let member: MemberBinding = rmp_serde::from_slice(&record).map_err(|e| {
            StorageError::Serialization(format!("the member record does not decode: {e}"))
        })?;
        Ok(member.group)
    }

    /// The checkpoint at `dir`, opened, when it stands at a position of the
    /// log of this store's group; the inner error says why it certainly does
    /// not: it was never finished, or is of another deployment, of another of
    /// its groups or of the store's time before a group. It may be another
    /// member's of the same group.
    ///
    /// # Errors
    ///
    /// Neither is proved: the checkpoint is damaged or cannot be read now, or
    /// it or this store names no deployment or no group.
    fn checkpoint_of_group(&self, dir: &Path) -> StorageResult<Result<Arc<Self>, String>> {
        let unproved = |what: &str| StorageError::Io(format!("{what} names no deployment"));
        let ours = crate::engine::metadata::bound_deployment(self)?
            .ok_or_else(|| unproved("this store"))?;
        let Some(seal) = super::read_seal(dir)? else {
            return Ok(Err("it was never finished".to_owned()));
        };
        if seal.sealed_by == super::deployment_tag(None) {
            return Err(unproved("the checkpoint's seal"));
        }
        if seal.sealed_by != super::deployment_tag(Some(ours)) {
            return Ok(Err(
                "it was sealed by a store of another deployment".to_owned()
            ));
        }
        // A store in a group keeps no journal of its own to seal.
        if seal.floor != 0 {
            return Ok(Err(format!(
                "it stands at entry {} of the store's own journal, not of the group's log",
                seal.floor
            )));
        }
        let checkpoint = Self::open_checkpoint(dir)?;
        let (theirs, ours) = (checkpoint.recorded_group()?, self.recorded_group()?);
        Ok(if theirs == ours {
            Ok(checkpoint)
        } else {
            Err(format!(
                "it holds the log of group {theirs}, not of group {ours}"
            ))
        })
    }

    /// The Raft log index a rebuild from the checkpoint at `dir` replays
    /// from, the lowest of its trees' bases; the inner error says why it
    /// holds nothing of this group's log. It is opened, so that is told here
    /// and not when it is needed.
    ///
    /// # Errors
    ///
    /// As [`Self::checkpoint_of_group`]; the checkpoint opens only with a
    /// loss, or none of its trees records a position.
    fn raft_base_of(&self, dir: &Path) -> StorageResult<Result<u64, String>> {
        let checkpoint = match self.checkpoint_of_group(dir)? {
            Ok(checkpoint) => checkpoint,
            Err(why) => return Ok(Err(why)),
        };
        let lossy = checkpoint
            .owed_open_repairs()
            .iter()
            .any(|repair| repair.tree.part != Partition::Raft);
        if lossy || !checkpoint.lossy_tables().is_empty() {
            return Err(StorageError::Io(format!(
                "the checkpoint {dir:?} opens only with a loss"
            )));
        }
        #[cfg(not(feature = "columnar"))]
        if checkpoint.keeps_unopened_tables()? {
            return Ok(Ok(0));
        }
        let coverage = checkpoint.raft_coverage()?;
        coverage
            .resume_point()
            .map(|(next, _)| Ok(next))
            .ok_or_else(|| Self::no_raft_position(dir))
    }

    /// The refusal of a checkpoint none of whose trees says where it stands
    /// in the group's log.
    fn no_raft_position(dir: &Path) -> StorageError {
        StorageError::Io(format!(
            "no tree of the checkpoint {dir:?} records a position of the group's log"
        ))
    }

    /// Keep the Raft log for a rebuild from the newest checkpoint under
    /// `root` one could start from: called before the log a reopened store
    /// holds is first purged. One that is certainly not of this group's log
    /// is passed over; with no other, the log is kept for none.
    ///
    /// One of which that cannot be told, damaged or unreadable now, may still
    /// be such a base. An older one needs more of the log, so it covers that
    /// one too; without any, the whole log stays until the next checkpoint is
    /// written. From then on `root` is [`Self::checkpoint_root`]. Blocks on
    /// the disk.
    pub fn keep_raft_log_for_checkpoints(&self, root: &Path) {
        *self.checkpoint_root.lock() = root.to_path_buf();
        let mut unproved = false;
        let dirs = crate::engine::rebuild::checkpoint_dirs(root).unwrap_or_else(|e| {
            tracing::warn!(error = %e, "the checkpoints cannot be listed");
            unproved = true;
            Vec::new()
        });
        for (_, dir) in dirs.iter().rev() {
            match self.raft_base_of(dir) {
                Ok(Ok(floor)) => {
                    self.set_raft_log_keep_from(floor);
                    return;
                }
                Ok(Err(why)) => {
                    tracing::warn!(checkpoint = %dir.display(), %why, "no rebuild can start from this checkpoint");
                }
                Err(e) => {
                    tracing::warn!(checkpoint = %dir.display(), error = %e, "whether a rebuild can start from this checkpoint cannot be told");
                    unproved = true;
                }
            }
        }
        if unproved {
            tracing::warn!("the group's log is kept whole until the next checkpoint");
            self.set_raft_log_keep_from(0);
        }
    }

    /// Write the checkpoint a later rebuild starts from, as the newest under
    /// [`Self::checkpoint_root`], and drop the older ones past the `keep`
    /// newest whole ones, itself included however low `keep` is. The log, the
    /// group's or the store's own journal, keeps what its trees lack from
    /// then on; until it is whole, and when it fails, the older ones stay and
    /// the log keeps what they need. One is made at a time. Returns where it
    /// is.
    ///
    /// Its number follows the highest one there and not a clock, which may
    /// step back: the newest would then be dropped as the oldest. A copy
    /// taken for any other purpose is [`Self::create_checkpoint`]'s, which
    /// leaves the log alone.
    ///
    /// A store of its own that has no deployment identity yet gets one first,
    /// durable before the checkpoint is taken: by it a rebuild tells this
    /// store's checkpoints from another's.
    ///
    /// # Errors
    ///
    /// As [`Self::create_checkpoint`]; [`StorageError::HistoryDomainMissing`]
    /// when the store holds history but has lost its identity; no rebuild
    /// could start from the checkpoint written, which is removed again; an
    /// older one cannot be removed, with the new one in place.
    pub fn create_rebuild_base(&self, keep: usize) -> StorageResult<PathBuf> {
        let _turn = self.making_base.lock();
        let root = self.checkpoint_root();
        let older = crate::engine::rebuild::checkpoint_dirs(&root)?;
        let number = match older.last() {
            Some((highest, _)) => highest.checked_add(1).ok_or_else(|| {
                StorageError::Io(format!("no checkpoint number is left under {root:?}"))
            })?,
            None => 0,
        };
        let target = root.join(format!(
            "{}{number:020}",
            crate::engine::rebuild::CHECKPOINT_PREFIX
        ));
        self.write_rebuild_base(&target)?;

        let mut kept = 1;
        for (_, dir) in older.iter().rev() {
            if kept < keep {
                // One a crash left unfinished, or of which that cannot be
                // told, takes no whole one's place.
                match crate::engine::rebuild::is_finished(dir) {
                    Ok(finished) => kept += usize::from(finished),
                    Err(e) => {
                        tracing::warn!(error = %e, "a checkpoint is kept beside the whole ones");
                    }
                }
                continue;
            }
            if let Err(e) = std::fs::remove_dir_all(dir) {
                // What the removal left on disk stays charged.
                self.footprints.removed_partly(dir);
                return Err(StorageError::Io(format!("remove checkpoint {dir:?}: {e}")));
            }
            self.footprints.removed_tree(dir);
        }
        Ok(target)
    }

    /// Write a rebuild base into `target` and move the log's floor to it.
    /// The caller has the turn.
    fn write_rebuild_base(&self, target: &Path) -> StorageResult<super::CheckpointSummary> {
        use std::sync::atomic::Ordering;

        if self.raft_fence().is_none() {
            // Before the capture, which then holds the binding it is sealed
            // with: an unnamed base is not told from another store's.
            self.found_deployment()?;
            return self.write_checkpoint(target, CheckpointUse::RebuildBase);
        }
        // A member takes its name from its group's log, never here. One that
        // holds history and lost it is refused before the store is copied.
        crate::engine::metadata::founding_candidate(self)?;
        // The first one has none before it to hold the log meanwhile: what is
        // held now is at or below what its trees will lack.
        let provisional = self.lowest_raft_base()?;
        let held = self.raft_log_keep_from.compare_exchange(
            u64::MAX,
            provisional,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        let written = self.write_checkpoint(target, CheckpointUse::RebuildBase);
        let written = written.and_then(|summary| {
            let floor = self.raft_base_of(target).and_then(|base| {
                base.map_err(|why| {
                    StorageError::Io(format!(
                        "no rebuild can start from the checkpoint {target:?}: {why}"
                    ))
                })
            });
            if floor.is_err() {
                self.discard_checkpoint(target);
            }
            Ok((summary, floor?))
        });
        match written {
            Ok((summary, floor)) => {
                self.set_raft_log_keep_from(floor);
                Ok(summary)
            }
            Err(e) => {
                if held.is_ok() {
                    // No other base was made meanwhile.
                    self.set_raft_log_keep_from(u64::MAX);
                }
                Err(e)
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
