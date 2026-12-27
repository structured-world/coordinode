//! Which changes a search evaluates from the store and not from an index.
//!
//! The full-text and vector indexes are maintained from the entries applied
//! to the store, each kind by a worker that follows them. The feed retains
//! the changes the worker's coverage does not reach yet; a search does not
//! wait for them, it evaluates the nodes they touched exactly, from the store
//! at its own snapshot. The changes written past that snapshot and those of
//! the transaction itself come on top, and whether the index can serve the
//! reader at all is judged apart from any of them.

use coordinode_core::budget::{BudgetStop, QueryBudget};
use coordinode_core::graph::node::NodeId;
use coordinode_modality::StoreError;
use coordinode_storage::engine::applied::{AppliedPosition, AppliedWatch, PendingKeys};
use coordinode_storage::engine::core::StorageEngine;
use rustc_hash::FxHashSet;

/// A set of changes an index's entries cannot be trusted for, from one source
/// of them or several put together.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexDelta {
    /// The nodes changed: the index's entries for them may be stale, missing
    /// or later than the reader's view.
    Nodes(FxHashSet<NodeId>),
    /// Which nodes changed is not known (writes were dropped from the feed or
    /// the store was replaced, until the rebuild covers that): no entry of
    /// the index can be trusted.
    Unknown,
}

impl IndexDelta {
    /// Whether this delta has no change. It says nothing of the changes other
    /// deltas have, nor that an index can serve a reader.
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Nodes(nodes) if nodes.is_empty())
    }

    /// This delta with `nodes` added: a transaction's own writes, which no
    /// index holds until it commits.
    #[must_use]
    pub fn with_nodes(self, nodes: impl IntoIterator<Item = NodeId>) -> Self {
        match self {
            Self::Nodes(mut set) => {
                set.extend(nodes);
                Self::Nodes(set)
            }
            Self::Unknown => Self::Unknown,
        }
    }

    /// Both deltas: unknown when either is.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        match other {
            Self::Nodes(nodes) => self.with_nodes(nodes),
            Self::Unknown => Self::Unknown,
        }
    }

    /// The nodes of `shard_id` written at or after storage seqno `since`: for
    /// a read at timestamp T (`since` = T + 1), the nodes whose state then an
    /// index of the current state does not hold; for a view at storage
    /// snapshot S, which holds what is stamped below S, `since` is S. The
    /// store keeps every version a readable snapshot can see, so the set is
    /// complete for any readable T.
    ///
    /// Asked while an index is held against its maintainer, after its
    /// [`IndexCoverage::delta`], the two name every node the index may hold
    /// as it became past the view: an entry still landing is in the coverage,
    /// one released from it is wholly in the store. Costs no walk of the
    /// store when nothing was written from `since` on.
    ///
    /// # Errors
    ///
    /// The store could not list the changed keys.
    pub fn written_since(
        engine: &StorageEngine,
        shard_id: u16,
        since: u64,
    ) -> Result<Self, StoreError> {
        use coordinode_modality::NodeStore as _;
        Ok(Self::Nodes(
            coordinode_modality::LocalNodeStore
                .written_since(engine, shard_id, since)?
                .into_iter()
                .collect(),
        ))
    }

    /// Whether the index's entry for `node` cannot be trusted.
    pub fn contains(&self, node: NodeId) -> bool {
        match self {
            Self::Nodes(nodes) => nodes.contains(&node),
            Self::Unknown => true,
        }
    }
}

/// The writes one kind of index has not folded, read from the feed its
/// worker follows.
#[derive(Debug)]
pub struct IndexCoverage {
    applied: AppliedPosition,
}

impl IndexCoverage {
    /// Coverage of the worker following `applied`, a retained subscription.
    pub fn new(applied: AppliedPosition) -> Self {
        Self { applied }
    }

    /// Advance the worker's coverage through `seq`. This does not establish
    /// that an index can serve a particular reader.
    pub fn release(&self, seq: u64) {
        self.applied.release(seq);
    }

    /// The outstanding changes the feed retains, of the entries applied before
    /// this call: the nodes of `shard_id` they wrote, or [`IndexDelta::Unknown`]
    /// while the feed cannot name them. Events the worker was given and has
    /// not [released](Self::release) are among them.
    pub fn delta(&self, shard_id: u16) -> IndexDelta {
        nodes_of(self.applied.pending(), shard_id)
    }

    /// Follow the entries that land under the view at storage snapshot
    /// `below` from now on, those landing at this moment included.
    pub(crate) fn watch(&self, shard_id: u16, below: u64) -> ViewWatch {
        ViewWatch {
            landing: self.applied.watch(below),
            shard_id,
        }
    }
}

/// The nodes of `shard_id` the entries behind `keys` wrote.
fn nodes_of(keys: PendingKeys, shard_id: u16) -> IndexDelta {
    match keys {
        PendingKeys::Unknown => IndexDelta::Unknown,
        PendingKeys::Known(events) => IndexDelta::Nodes(
            events
                .iter()
                .flat_map(|keys| keys.iter())
                .filter_map(|key| coordinode_core::graph::node::decode_written_node(key))
                .filter(|(shard, _)| *shard == shard_id)
                .map(|(_, id)| id)
                .collect(),
        ),
    }
}

/// The nodes that change under one search's view while the search runs.
///
/// Entries land out of the order of their timestamps, so a view fixed by a
/// timestamp does not alone fix what is read at it: a commit stamped below
/// it can land between two reads of one search. The search reads the nodes
/// of such commits again instead of holding any of them off.
#[derive(Debug)]
pub(crate) struct ViewWatch {
    landing: AppliedWatch,
    shard_id: u16,
}

impl ViewWatch {
    /// The nodes of the commits that began to land since the last report,
    /// without waiting; such a commit may be there in part. Unknown when the
    /// feed no longer holds all of them.
    pub(crate) fn landed(&mut self) -> IndexDelta {
        nodes_of(self.landing.landed(), self.shard_id)
    }

    /// Wait until every commit reported so far is there whole.
    ///
    /// # Errors
    ///
    /// The stop of `budget`.
    pub(crate) fn settle(&mut self, budget: &QueryBudget) -> Result<(), BudgetStop> {
        self.landing.settle(budget)
    }
}
