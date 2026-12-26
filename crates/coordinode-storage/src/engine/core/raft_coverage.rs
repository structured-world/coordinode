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
use std::path::Path;
use std::sync::Arc;

use coordinode_core::txn::proposal::Mutation;
use lsm_tree::AbstractTree;

use super::{Deployment, PartitionRepair, Rows, StorageEngine, claim_checkpoint_dir};
use crate::engine::MAX_DERIVED_EFFECTS;
use crate::engine::coverage::{self, Domain, Mark, TreeCoverage};
use crate::engine::partition::Partition;
use crate::engine::scope::{NamespaceId, TreeId};
use crate::error::{StorageError, StorageResult};

/// Directory under the data dir where partitions are captured for a copy to
/// another node. Nothing under it outlives the copy; the engine clears what
/// a crash left behind when it opens.
pub(super) const PARTITION_CAPTURE_DIR: &str = "partition-capture";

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
    /// The highest `through` among them.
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
        if !self.ahead.is_empty() && self.next >= self.furthest {
            // The allocation goes too: a restart can bring back every tree.
            self.ahead = rustc_hash::FxHashMap::default();
            self.furthest = 0;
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
    pub fn skips(&self, tree: TreeId, index: u64) -> bool {
        index < self.floor(tree)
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

/// The tree mutation `m` writes, under the namespace marker `namespace`:
/// a deployment partition's tree is the system set's, any other the
/// namespace's. `None` for a marker, which writes nothing and is kept
/// whatever is skipped, and for a namespace partition's write no marker
/// names, which no tree skips.
fn tree_of(m: &Mutation, namespace: Option<NamespaceId>) -> Option<TreeId> {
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
        // Authorized and left out before the unit applies.
        Mutation::Namespace(_) | Mutation::Actor(_) => return None,
    };
    if part.is_deployment() {
        Some(TreeId::system(part))
    } else {
        namespace.map(|ns| TreeId::namespace(ns, part))
    }
}

/// What every tree records of the Raft entries it holds, read when the
/// state machine opens.
#[derive(Debug)]
pub struct RaftCoverage {
    trees: HashMap<TreeId, TreeCoverage>,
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
    pub fn holds(&self, tree: TreeId, index: u64, sub: u32) -> bool {
        self.trees
            .get(&tree)
            .is_some_and(|c| c.contains(index, sub))
    }

    /// The lowest base across the trees with the payload written beside it:
    /// every entry below it is in every tree, so the state machine resumes
    /// there. `None` when no tree carries a record.
    #[must_use]
    pub fn resume_point(&self) -> Option<(u64, &[u8])> {
        self.trees
            .values()
            .filter_map(TreeCoverage::base)
            .min_by_key(|(next, _)| *next)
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

    /// Every tree the record was read from.
    pub fn trees(&self) -> impl Iterator<Item = TreeId> + '_ {
        self.trees.keys().copied()
    }

    /// One past the highest entry any tree records: from there on, no tree
    /// holds anything the state machine has to skip.
    #[must_use]
    pub fn skip_until(&self) -> u64 {
        self.trees
            .values()
            .map(TreeCoverage::next_uncovered)
            .max()
            .unwrap_or(0)
    }
}

impl Deployment {
    /// Let the trees replaced since the last call serve the views this
    /// member's log settles, once the applies stand at `next`; returns at
    /// once when none waits for that. Call with the applies paused.
    ///
    /// A tree replaced whole (an installed snapshot, a peer's copy) refuses
    /// every view up to the moment it was replaced, by this member's clock.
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
        // The sentinel of nothing owed is past every position.
        next >= owed_at && owed_at != u64::MAX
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

    /// Bring down the floors of the replaced trees and settle the closed
    /// bound, or note from which position that can be done.
    ///
    /// Only a tree that records its replacement is touched, and only while
    /// its floor is the one the replacement left: a floor the collection of
    /// history raised since is never lowered.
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
            let mut ahead = None;
            for (_, tree) in self.coordinator.trees() {
                let Some(left) = coverage::replaced_floor(&tree)? else {
                    continue;
                };
                let holds_to = TreeCoverage::read(&tree, Domain::Raft)?.next_uncovered();
                if holds_to > next {
                    ahead = ahead.max(Some(holds_to));
                    continue;
                }
                if tree.retention_floor() == left && left >= whole_at {
                    tree.lower_retention_floor(whole_at - 1)?;
                }
                // After the floor: a crash between the two finds the record
                // beside another floor, and only drops it.
                coverage::clear_replaced(&tree, self.next_seqno());
            }
            if let Some(holds_to) = ahead {
                owed_at = holds_to;
            }
        }
        self.trees_owed_at.store(owed_at, Ordering::Release);
        self.settle_view();
        Ok(())
    }

    /// Read the Raft coverage record of every partition tree.
    ///
    /// # Errors
    ///
    /// A tree read failure, or a malformed record.
    pub fn raft_coverage(&self) -> StorageResult<RaftCoverage> {
        let open = self.coordinator.trees();
        let mut trees = HashMap::with_capacity(open.len());
        for (id, tree) in &open {
            trees.insert(*id, TreeCoverage::read(tree, Domain::Raft)?);
        }
        Ok(RaftCoverage { trees })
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
        skip: impl Fn(TreeId) -> bool,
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
        skip: impl Fn(TreeId) -> bool,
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
        skip: impl Fn(TreeId) -> bool,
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
    /// `next`, and a fold would lower it.
    pub fn fold_raft_coverage(
        &self,
        from: u64,
        next: u64,
        payload: &[u8],
        ahead: impl Fn(TreeId) -> bool,
    ) {
        // Above every marker below `next`: those proposals were applied, and
        // the oracle advanced past their commit_ts, before this call.
        let at = self.next_seqno();
        for (id, tree) in &self.coordinator.trees() {
            if !ahead(*id) {
                coverage::write_fold(tree, Domain::Raft, from, next, payload, at);
            }
        }
        // A fold can land in a memtable a rotation just emptied.
        self.coordinator.flush_trigger().wrote_unmeasured();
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
    /// exist), for [`Self::open_checkpoint`]. Taken with the applies paused,
    /// the capture is the partition at the applies' position.
    ///
    /// # Errors
    ///
    /// `target` exists or cannot be created, or the tree's checkpoint fails.
    pub fn capture_partition(&self, partition: Partition, target: &Path) -> StorageResult<()> {
        claim_checkpoint_dir(target)?;
        let tree = self.tree(partition)?;
        self.flush_memtables(tree)?;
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
    /// # Errors
    ///
    /// The capture cannot be opened.
    pub(crate) fn open_capture(&self, dir: &Path, partition: Partition) -> StorageResult<Self> {
        let capture = Deployment::open_checkpoint(dir)?;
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
        self.visit_replicated_rows(partition, |key, value| rows.push((key, value.to_vec())))?;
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
        self.visit_replicated_rows(partition, |key, value| {
            bytes += (key.len() + value.len()) as u64;
        })?;
        Ok(bytes)
    }

    /// Hand `visit` each of the rows [`Self::replicated_rows`] names, all
    /// read at one cut.
    fn visit_replicated_rows(
        &self,
        partition: Partition,
        mut visit: impl FnMut(Vec<u8>, lsm_tree::UserValue),
    ) -> StorageResult<()> {
        let snapshot = self.snapshot();
        for guard in self.snapshot_prefix_iter(&snapshot, partition, &[])? {
            let (key, value) = guard.into_stored()?;
            if !is_node_local(partition, &key) {
                visit(key, value);
            }
        }
        if partition == Partition::Deployment {
            self.visit_closure_rows_at(snapshot, visit)?;
        }
        Ok(())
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
        let checkpoint = Deployment::open_checkpoint(checkpoint_dir)?;
        let ckpt = if partition.is_deployment() {
            checkpoint.member_engine()
        } else {
            checkpoint.engine(self.namespace())?
        };
        let rows = ckpt.replicated_rows(partition)?;
        let held = RaftHeld(TreeCoverage::read(ckpt.tree(partition)?, Domain::Raft)?);
        Ok((rows, held))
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
        if partition == Partition::Raft {
            return Err(StorageError::InvalidConfig(
                "the Raft partition holds this node's vote and log metadata; \
                 it is never rebuilt from another copy"
                    .into(),
            ));
        }
        // The repair is taken before anything changes: a second repair of the
        // partition is refused with the index transfer status and the tree
        // as they were.
        let id = self.tree_id(partition);
        let repair = self.enter_repair(id)?;
        // Read before anything is cleared, under the repair: no other repair
        // moves them meanwhile, and a failure leaves the tree as it was. Only
        // their prefixes are read: a partition repaired because a table of it
        // is corrupt would otherwise fail on that table before the repair
        // could drop it. As they are now, not at a view: they belong to this
        // node and to no commit, and a tree an unfinished install replaced
        // answers no view from before it ([`Deployment::begin_install`]).
        let snapshot = self.coordinator.current_seqno();
        // As stored, revisions included: written back as they were.
        let mut keep: Rows = Vec::new();
        for prefix in node_local_prefixes(partition) {
            keep.extend(self.snapshot_prefix_scan_stored(&snapshot, partition, prefix)?);
        }
        // Durable with the intent, before the clear: a crash after it leaves
        // them in the intent, not only in a memtable.
        self.record_kept(id, &keep)?;
        // The copies the index tree receives are qualified only by the
        // inventory the transfer brings, taken once they are in place.
        if partition == Partition::Idx {
            self.begin_index_transfer()?;
        }
        // The copy, this member's own rows and its installations replace the
        // tree's content in one step: a reader finds the content before or
        // the content after, never a tree cleared and half filled, and a
        // failure or a crash before the step leaves the tree as it was.
        let tree = self.tree(partition)?;
        let installations = self.installations_of(partition);
        let mut content: Vec<(std::borrow::Cow<'_, [u8]>, &[u8])> =
            Vec::with_capacity(rows.len() + keep.len());
        {
            // The rows are addressed as the application addresses them; in
            // the index tree each generation's rows go to this member's
            // installation, bound here when it has none.
            let mut addressing = crate::engine::installation::Addressing::new(
                installations,
                tree,
                self.next_seqno(),
            );
            for (key, value) in rows.iter().chain(&keep) {
                let stored = match installations {
                    Some(_) => std::borrow::Cow::Owned(addressing.point(key)?.to_vec()),
                    None => std::borrow::Cow::Borrowed(key.as_slice()),
                };
                content.push((stored, value.as_slice()));
            }
        }
        // Read after every binding the rows needed: the tree carries them.
        let catalog = installations.map_or_else(Vec::new, |i| i.stored());
        content.extend(
            catalog
                .iter()
                .map(|(key, value)| (std::borrow::Cow::Borrowed(key.as_slice()), value.as_slice())),
        );
        // In key order, as an ingestion takes them. Of two rows at one key
        // the later of the list stands: a member's own over the copy's.
        content.sort_by(|a, b| a.0.cmp(&b.0));
        let mut ingestion = tree
            .replacing_ingestion()?
            .expected_entries(content.len() as u64);
        let mut rows_in = content.iter().peekable();
        while let Some((key, value)) = rows_in.next() {
            if rows_in.peek().is_some_and(|(next, _)| next == key) {
                continue;
            }
            ingestion.write(key.as_ref(), *value)?;
        }
        // From the replacement on the tree serves no view the log settled,
        // until [`Deployment::serve_replaced_trees`] says from where it does.
        self.trees_owed_at
            .store(0, std::sync::atomic::Ordering::Release);
        self.pending_commits().note_settled(0);
        ingestion.finish()?;
        coverage::write_replaced(tree, self.next_seqno());
        self.partition_tree_replaced(partition, tree)?;
        Ok(repair)
    }

    /// Replace each partition of `partitions` with its rows from a Raft
    /// snapshot standing at `next` (`payload` is the log id of entry
    /// `next - 1`), and bind every tree to that position, or to its own in
    /// `ahead` for a partition the snapshot holds further along. The rows of
    /// one partition at a time are read from `rows_of`, so memory holds one
    /// partition, not the snapshot. Every replaced partition is under a
    /// rebuild intent from before its clear until every tree's record is on
    /// disk, so a crash in between leaves an intent, never a tree that claims
    /// entries it lost. Call with the applies paused.
    ///
    /// # Errors
    ///
    /// The errors of `rows_of`, [`Self::begin_partition_rebuild`] and
    /// [`Deployment::reset_raft_coverage`], a flush failure, or an intent removal
    /// failure.
    pub fn install_raft_image(
        &self,
        partitions: &[Partition],
        mut rows_of: impl FnMut(Partition) -> StorageResult<Rows>,
        next: u64,
        payload: &[u8],
        ahead: &[(TreeId, RaftPosition)],
        index_inventory: Option<&[u8]>,
    ) -> StorageResult<()> {
        let started = std::time::Instant::now();
        // Every partition's repair is held until its tree is installed and
        // durable; a failure drops them, leaving the partitions owed.
        let mut repairs = Vec::with_capacity(partitions.len());
        for &partition in partitions {
            let rows = rows_of(partition)?;
            repairs.push(self.begin_partition_rebuild(partition, &rows)?);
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
        // The index's inventory is taken, and the Schema tree's ledger
        // installed, while its repair still holds it.
        for repair in repairs {
            let partition = repair.partition();
            self.finish_rebuild_with(repair, || {
                self.establish_replaced(partition, index_inventory)
            })?;
        }
        tracing::debug!(
            partitions = partitions.len(),
            rebuild_ms = rebuilt.as_secs_f64() * 1e3,
            bind_ms = bound_in.as_secs_f64() * 1e3,
            finish_ms = (started.elapsed() - rebuilt - bound_in).as_secs_f64() * 1e3,
            "installed a Raft image"
        );
        Ok(())
    }

    /// Record that the partition `repair` rebuilt holds every entry below
    /// `next`, persist it, drop the rebuild intent and end the repair.
    /// `payload` is the log id of entry `next - 1`.
    ///
    /// # Errors
    ///
    /// A flush or intent removal failure.
    pub fn finish_raft_rebuild(
        &self,
        repair: PartitionRepair<'_>,
        next: u64,
        payload: &[u8],
    ) -> StorageResult<()> {
        // Another store's repair is refused before anything changes here.
        self.check_repair(&repair)?;
        let partition = repair.partition();
        let tree = self.tree(partition)?;
        // Written after the rebuilt data, so a persisted record implies the
        // data it covers is persisted.
        coverage::write_fold(tree, Domain::Raft, 0, next, payload, self.next_seqno());
        // A partition copy carries no inventory: every index copy in it is
        // unknown until checked here, under the repair, so no next repair's
        // transfer is taken for this one's. The Schema tree's ledger is
        // installed under the repair too.
        self.finish_rebuild_with(repair, || self.establish_replaced(partition, None))?;
        // The partition was replaced wholesale, from a peer's copy or a
        // checkpoint: followers of the applies read it afresh.
        self.applied_feed.replaced(Some(self.tree_id(partition)));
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
        let Some(fence) = self.raft_fence() else {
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
        let Some(fence) = self.raft_fence() else {
            if whole {
                let repair = self.begin_partition_rebuild(partition, &copy.rows)?;
                return self
                    .finish_rebuild_with(repair, || self.establish_replaced(partition, None));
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
        self.finish_raft_rebuild(repair, next, payload)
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
        self.flush_partition_trees()?;
        // A snapshot now stands in the store in place of whatever the
        // applies had built: followers of the applies read it afresh.
        self.applied_feed.replaced(None);
        self.note_field_dictionary_change();
        Ok(())
    }

    /// Record, durably, that the consensus log's own tree holds the entries
    /// below `next`: the one tree a snapshot carries no rows of, bound once
    /// every partition the snapshot replaces is installed.
    ///
    /// # Errors
    ///
    /// A flush failure.
    pub fn bind_raft_log_tree(&self, next: u64, payload: &[u8]) -> StorageResult<()> {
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
        for (_, tree) in &trees {
            self.flush_memtables_in_order(tree)?;
        }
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
        // The log holds these records until this returns: they can wait for
        // room beside what the next open needs.
        for (_, tree) in self.coordinator.trees() {
            self.persist_memtables_in_order(&tree, true)?;
        }
        self.sync_endpoint_devices()?;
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
    /// carries a record.
    fn lowest_raft_base(&self) -> StorageResult<u64> {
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
    /// checkpoint ([`Self::checkpoint_raft_floor`]); `u64::MAX` when none
    /// needs it.
    pub fn set_raft_log_keep_from(&self, index: u64) {
        self.raft_log_keep_from
            .store(index, std::sync::atomic::Ordering::Release);
    }

    /// The lowest Raft log index some tree of the checkpoint at
    /// `checkpoint_dir` may lack: the lowest of its trees' bases.
    ///
    /// # Errors
    ///
    /// The checkpoint cannot be opened or read.
    pub fn checkpoint_raft_floor(checkpoint_dir: &Path) -> StorageResult<u64> {
        let ckpt = Self::open_checkpoint(checkpoint_dir)?;
        let mut floor = u64::MAX;
        for (_, tree) in ckpt.coordinator.trees() {
            let held = TreeCoverage::read(&tree, Domain::Raft)?;
            floor = floor.min(held.base().map_or(0, |(next, _)| next));
        }
        Ok(if floor == u64::MAX { 0 } else { floor })
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
