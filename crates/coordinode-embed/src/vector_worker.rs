//! Incremental HNSW maintenance from the applied commits.
//!
//! [`VectorIndexWorker`] follows the entries this node's Raft state machine
//! applies (on an embedded store without Raft, its local commits) and keeps
//! every registered vector index current with the node records they wrote,
//! removals included. It works from what has applied, never from the log:
//! an entry appended to the log may never commit, and one committed is not in
//! the store until it applies, so reading the log ahead of the applies would
//! insert vectors that never become data and pass over writes that land after
//! an index build has stopped watching. The graph itself is never
//! replicated; each member derives its own.
//!
//! The worker reads each record as it stands rather than the value the entry
//! carried, so a merge, a later write or a delete all reconcile the same way.
//! A partition replaced wholesale (a snapshot installed, a partition installed
//! from a peer) or a queue the worker fell behind on is answered with a
//! rebuild of every index from the store.

use std::sync::Arc;

use coordinode_core::graph::intern::FieldRegistrar;
use coordinode_core::graph::node::{NodeId, NodeRecord};
use coordinode_core::schema::label_id::LabelId;
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_modality::{GenerationId, LocalNodeStore, NodeStore as _};
use coordinode_query::index::membership::LabelCarriers;
use coordinode_query::index::selection::{BothCarriers, FollowError, Held, read_again_if_unread};
use coordinode_query::index::{
    BuildOutcome, BuildTarget, BuildToken, IndexCoverage, IndexDefinition, TierState, VectorBuild,
    VectorIndexRegistry,
};
use coordinode_search::tantivy::Scope;
use coordinode_storage::engine::applied::{
    AppliedEvent, AppliedPosition, AppliedStop, AppliedSubscription, AppliedWaitEnd,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::pending::ViewScope;
use coordinode_storage::engine::transaction::Transaction;
use coordinode_vector::hnsw::AdmissionError;
use rustc_hash::{FxHashMap, FxHashSet};

/// Most applied entries folded together, bounding how long one fold keeps
/// the indexes' write locks busy.
const BATCH: usize = 256;

/// Background thread that keeps this process's vector indexes current with
/// the Raft entries applied on this node.
pub struct VectorIndexWorker {
    stop: BuildToken,
    /// Ends the worker's wait for the next applied entry.
    applied_stop: AppliedStop,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl VectorIndexWorker {
    /// Spawn the worker on `applied`, a retained subscription to the Node
    /// partition opened before the indexes were last built from the store,
    /// so no applied entry falls between the two. It releases the events it
    /// has folded through `coverage`. `shard_id` is the shard whose node rows
    /// the indexes hold.
    pub fn spawn(
        engine: Arc<StorageEngine>,
        applied: AppliedSubscription,
        registry: Arc<VectorIndexRegistry>,
        fields: Arc<dyn FieldRegistrar>,
        coverage: Arc<IndexCoverage>,
        shard_id: u16,
    ) -> Self {
        let stop = registry.new_build_token();
        let applied_stop = applied.stopper();
        registry.held_changes().maintained_by(applied.nudger());
        let worker = Worker {
            engine,
            position: applied.position(),
            applied,
            registry,
            fields,
            coverage,
            shard_id,
            stop: stop.clone(),
        };
        let handle = std::thread::Builder::new()
            .name("vec-applied-worker".to_string())
            .spawn(move || worker.run())
            .map_err(|e| tracing::error!(error = %e, "could not start the vector index worker"))
            .ok();
        Self {
            stop,
            applied_stop,
            handle,
        }
    }

    /// Signal the worker to stop and wait for it to exit. A rebuild in
    /// progress stops at its next check.
    pub fn shutdown(mut self) {
        self.stop_and_join();
    }

    fn stop_and_join(&mut self) {
        self.stop.cancel();
        self.applied_stop.stop();
        if let Some(handle) = self.handle.take()
            && handle.join().is_err()
        {
            tracing::error!("the vector index worker panicked");
        }
    }
}

impl Drop for VectorIndexWorker {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

/// What the watermark still owes: the highest commit folded by the rounds
/// since it last reached one, which the complete cut has not reached yet.
#[derive(Debug, Clone, Copy)]
struct Owed {
    /// The commit timestamp the watermark is to reach.
    target: u64,
    /// The last event the latest of those rounds folded.
    seq: u64,
}

/// The catalog the indexes were last brought in line with, which says up to
/// where a claim about what they hold stands.
struct Followed {
    /// Every commit at or below this was in the catalog the look read; 0
    /// when none was known to be.
    through: u64,
    /// The carriers in force of each index's label in it, by label and
    /// property.
    carriers: FxHashMap<(String, String), Option<LabelCarriers>>,
}

/// What the catalog says of the labels of the indexes, of one state of it.
struct Catalog {
    /// As [`Followed::through`].
    through: u64,
    /// Of each index's label, in the order of the definitions: its carriers,
    /// and the certification proving the change between the two.
    carriers: Vec<(BothCarriers, Option<GenerationId>)>,
}

/// What preparing an index for a change came to.
enum Prepared {
    /// It holds the change, or its record moved on or the worker is stopping
    /// before it did.
    Ended,
    /// It did not take the vector of a member the change brings; its record
    /// is at this revision.
    Refused(u64, AdmissionError),
}

/// What a look at the catalog found.
struct Synced {
    /// An index holds neither interpretation of its label: only a rebuild
    /// brings it back.
    stale: bool,
    followed: Followed,
}

/// What woke the worker's wait for the next round.
enum Woken {
    /// The first event of the next round.
    Event(AppliedEvent),
    /// The watermark caught up as far as it could: wait again.
    Again,
    /// No event: a change of what a type implies, or a stop.
    Interrupted,
}

/// The events of one round, folded together.
struct Round {
    /// The keys the round's commits wrote.
    keys: FxHashSet<Vec<u8>>,
    /// Whether an event replaced the store's contents.
    replaced: bool,
    /// The last event of the round.
    last_seq: u64,
    /// The highest commit timestamp among the round's events.
    last_commit: u64,
}

/// Whether a vector an index's graph holds is known to be the one the tree of
/// exact vectors has. A repair of that tree takes the nodes as they are then,
/// so it may leave the vector of a change the worker has not folded yet, which
/// a later one put back to what the graph holds. Every such change was staged
/// before the repair read it: once the events staged by its end are folded,
/// each storing its node's vector whatever the graph holds, the two agree
/// again.
#[derive(Default)]
struct TierTrust {
    /// The repairs of the tree seen so far.
    repairs: u64,
    /// The last event staged when the latest of them was noticed, until the
    /// rounds cover it.
    doubted_through: Option<u64>,
}

impl TierTrust {
    /// What the graph says of the tree, `repairs` of which have begun.
    /// Called holding the set of trees, so each has ended; `staged` is the
    /// last event staged.
    fn look(&mut self, repairs: u64, staged: impl FnOnce() -> u64) -> TierState {
        if self.repairs != repairs {
            self.repairs = repairs;
            self.doubted_through = Some(staged());
        }
        match self.doubted_through {
            Some(_) => TierState::RepairedSince,
            None => TierState::MatchesGraph,
        }
    }

    /// Every event up to `seq` is in the indexes.
    fn covered(&mut self, seq: u64) {
        self.doubted_through = self.doubted_through.filter(|through| *through > seq);
    }
}

struct Worker {
    engine: Arc<StorageEngine>,
    applied: AppliedSubscription,
    /// How far the store's events were offered, read before a rebuild.
    position: AppliedPosition,
    registry: Arc<VectorIndexRegistry>,
    /// Read afresh for each fold: an entry can carry a property registered
    /// after the worker started.
    fields: Arc<dyn FieldRegistrar>,
    /// Where the events the indexes hold are released, so searches stop
    /// answering their nodes from the store.
    coverage: Arc<IndexCoverage>,
    shard_id: u16,
    /// Cancelled when the worker is asked to stop; also stops its rebuilds.
    stop: BuildToken,
}

impl Worker {
    fn run(self) {
        tracing::info!("vector index worker started");
        // Set while events the indexes do not hold are taken but unreleased:
        // releasing a later batch would release them too, so every round
        // rebuilds until one rebuild covers them.
        let mut behind = false;
        // Whether the indexes may hold other interpretations than the catalog
        // does: at the start, after a nudge, and after every rebuild, which
        // fills them for the facts in force and drops a change they followed.
        // Kept until a look at the catalog succeeds: the nudge that told of
        // the change is spent, and no other need come.
        let mut unfollowed = true;
        // What the watermark still owes: the highest commit the rounds since
        // it last caught up folded, kept across newer rounds and events.
        let mut owed: Option<Owed> = None;
        // The last commit the rounds folded, owed again whenever the indexes
        // were brought to another interpretation of their labels: a claim
        // refused under the one they left stands under the new one, and no
        // later write need come to make it.
        let mut folded: Option<Owed> = None;
        // The catalog the last look brought the indexes in line with; `None`
        // from a look that failed until one succeeds.
        let mut followed: Option<Followed> = None;
        let mut tier = TierTrust::default();
        while !self.stop.is_cancelled() {
            // Writes that keep coming never leave the queue empty, which is
            // when a wait looks at the nudge: one is taken here, between two
            // rounds, before the look it asks for.
            if self.applied.take_nudge() || unfollowed {
                match self.sync_selections_logged() {
                    None => {
                        unfollowed = true;
                        followed = None;
                    }
                    // An index holding neither interpretation of its label is
                    // rebuilt under the one in force, then follows a change
                    // still certified like any other.
                    Some(Synced { stale: true, .. }) => {
                        followed = None;
                        match self.rebuild() {
                            Refilled::Covered(seq) => {
                                behind = false;
                                self.coverage.release(seq);
                                unfollowed = true;
                                // Every event up to `seq` is in the indexes
                                // now; the commits owed were folded before.
                                for debt in [&mut owed, &mut folded].into_iter().flatten() {
                                    debt.seq = debt.seq.max(seq);
                                }
                                continue;
                            }
                            // Nothing was touched: a look that failed, taken
                            // again by the next wake-up, which a reader the
                            // index cannot answer asks for.
                            Refilled::Untouched(e) => {
                                unfollowed = true;
                                self.registry.held_changes().looked(e.is_unread());
                            }
                            // The next round rebuilds, and the look follows
                            // it. Nothing proven carries past the failure.
                            Refilled::Failed => {
                                self.registry.held_changes().looked(false);
                                behind = true;
                                unfollowed = false;
                                owed = None;
                                folded = None;
                                continue;
                            }
                        }
                    }
                    Some(synced) => {
                        unfollowed = false;
                        self.publish_left_claims(&synced.followed);
                        followed = Some(synced.followed);
                        owed = owed.or(folded);
                    }
                }
            }
            let first = match self.wait_first(&mut owed, followed.as_ref(), &mut unfollowed) {
                Woken::Event(event) => event,
                Woken::Again => continue,
                Woken::Interrupted => {
                    // Woken for a change of what a type implies.
                    unfollowed = true;
                    continue;
                }
            };
            // A complete cut: every commit at or below it has landed here,
            // and a commit stages its event before it becomes visible, so
            // each of theirs is among the events staged by now, published or
            // not. Once those are in the indexes, so is every write at or
            // below the cut, whatever order the commits took their
            // timestamps in or reached this member's log in.
            let cut = self.engine.complete_cut();
            let offered = self.position.staged();
            let round = self.take_round(first);
            let replaced = round.replaced;
            let last_commit = round.last_commit;
            #[cfg(any(test, feature = "test-hooks"))]
            before_fold();
            let covered = self.fold_round(round, behind, &mut tier).or_else(|| {
                // A rebuild fills the indexes for the facts in force then,
                // and one that fails may have refilled some of them.
                unfollowed = true;
                followed = None;
                match self.rebuild() {
                    Refilled::Covered(seq) => Some(seq),
                    Refilled::Untouched(_) | Refilled::Failed => None,
                }
            });
            // A failed rebuild releases nothing and claims nothing: searches
            // keep answering those nodes from the store until a later round's
            // rebuild covers them.
            let Some(seq) = covered else {
                // Nothing proven carries past a failed rebuild.
                owed = None;
                folded = None;
                behind = true;
                continue;
            };
            behind = false;
            tier.covered(seq);
            // The watermark reaches the cut only when this round covered
            // every event staged when the cut was taken; otherwise a later
            // round does.
            let claimed = cut
                .filter(|_| seq >= offered)
                .map(|cut| self.claim(cut, followed.as_ref()));
            self.coverage.release(seq);
            // What the watermark owes: the highest commit the rounds folded,
            // this one's last included, that the cut or an index's claim has
            // not reached. A newer event defers it, never drops it; a
            // replacement proves nothing about the commits before it.
            (owed, folded) = if replaced {
                (None, None)
            } else {
                let target = folded.map_or(last_commit, |f| f.target.max(last_commit));
                let last = Owed { target, seq };
                let reached = |at: Option<u64>| at.is_some_and(|at| at >= target);
                let refused = reached(cut) && claimed.is_some() && !reached(claimed);
                unfollowed |= refused;
                ((refused || !reached(cut)).then_some(last), Some(last))
            };
        }
        tracing::info!("vector index worker stopped");
    }

    /// Asleep until an entry applies, the catalog changes or the worker is
    /// stopped: the first event of the next round.
    ///
    /// While the watermark owes a commit, one look at the commits in flight
    /// decides the wait: one still at or below it is waited for until it
    /// withdraws (a withdrawal since that look is seen by the wait itself);
    /// with none, the cut is taken again before sleeping, and what still
    /// holds it (the closed bound, an entry not yet published, a newer event)
    /// comes as an event.
    ///
    /// Nothing is claimed while the last look at the catalog failed
    /// (`followed` is `None`): the debt waits for one that succeeds. A claim
    /// an index refused asks for a look, `unfollowed`, before the wait.
    fn wait_first(
        &self,
        owed: &mut Option<Owed>,
        followed: Option<&Followed>,
        unfollowed: &mut bool,
    ) -> Woken {
        let pending = self.engine.pending_commits();
        let first = match *owed {
            // The watermark is the deployment's complete cut, so every commit
            // in flight holds it.
            Some(o)
                if pending
                    .in_flight_at(o.target, ViewScope::Deployment)
                    .is_some() =>
            {
                let mut withdrawn = pending.complete_at(o.target, ViewScope::Deployment);
                match self
                    .applied
                    .next_or(None, std::pin::Pin::new(&mut withdrawn))
                {
                    AppliedWaitEnd::Event(event) => Some(event),
                    AppliedWaitEnd::Ready => {
                        *owed = self.catch_up(o, followed, unfollowed);
                        return Woken::Again;
                    }
                    AppliedWaitEnd::Interrupted => None,
                }
            }
            Some(o) if followed.is_some() => {
                *owed = self.catch_up(o, followed, unfollowed);
                if owed.is_none() || *unfollowed {
                    return Woken::Again;
                }
                self.applied.next(None)
            }
            _ => self.applied.next(None),
        };
        first.map_or(Woken::Interrupted, Woken::Event)
    }

    /// The events of one round, from `first` on: up to [`BATCH`] taken
    /// without waiting.
    fn take_round(&self, first: AppliedEvent) -> Round {
        let mut round = Round {
            keys: FxHashSet::default(),
            replaced: false,
            last_seq: 0,
            last_commit: 0,
        };
        let mut taken = 0usize;
        let mut event = Some(first);
        while let Some(current) = event {
            match current {
                AppliedEvent::Keys {
                    seq,
                    commit_ts,
                    keys: written,
                    ..
                } => {
                    round.last_seq = round.last_seq.max(seq);
                    round.last_commit = round.last_commit.max(commit_ts);
                    round.keys.extend(written.iter().cloned());
                }
                AppliedEvent::Replaced => round.replaced = true,
            }
            taken += 1;
            event = if taken < BATCH {
                self.applied.try_next()
            } else {
                None
            };
        }
        round
    }

    /// Fold a round into the indexes: the last event they now cover, or
    /// `None` when only a rebuild covers it, because it replaced the store,
    /// an earlier round fell `behind`, or the fold failed.
    fn fold_round(&self, round: Round, behind: bool, tier: &mut TierTrust) -> Option<u64> {
        if round.replaced || behind {
            return None;
        }
        match self.fold(round.keys, tier) {
            Ok(()) => Some(round.last_seq),
            Err(e) => {
                // The entries are applied and stay in the store; reading them
                // all again is the one way not to drop these.
                tracing::warn!(error = %e, "vector index worker could not fold applied nodes; rebuilding");
                None
            }
        }
    }

    /// Raise the watermark to the complete cut as it stands, for what `owed`
    /// names, and what it still owes after. Raised only while no event past
    /// the round that owes it was staged: a newer one, published or still
    /// landing, may hold a commit at or below the cut that no round folded
    /// yet, and the round that folds it confirms the debt instead. The cut
    /// is read before the events staged, so every commit at or below it is
    /// among them by then.
    fn catch_up(
        &self,
        owed: Owed,
        followed: Option<&Followed>,
        unfollowed: &mut bool,
    ) -> Option<Owed> {
        let cut = self.engine.complete_cut_now();
        if owed.seq < self.position.staged() {
            return Some(owed);
        }
        let Some(cut) = cut else {
            return Some(owed);
        };
        if self.claim(cut, followed) >= owed.target {
            return None;
        }
        // Complete, and an index still does not claim it: it holds another
        // interpretation than the catalog, or the look is too old to tell.
        *unfollowed |= cut >= owed.target;
        Some(owed)
    }

    /// Raise the freshness of every index to `cut`, every write at or below
    /// which was folded, or as far below it as is proven: how far every
    /// index was raised, or left to its build to raise it.
    ///
    /// The fold judged each write by the carriers the index holds. That
    /// covers the cut only while they are the ones in force at it: those the
    /// last look found, with no commit of the catalog since at or below the
    /// cut. A complete cut has every such commit landed, so the catalog's
    /// last commit tells, with no read of it; one past what the look covers
    /// holds the claim at that.
    ///
    /// An index a build has yet to finish left the writes to it. Its claim
    /// waits for the build, which compares the carriers itself.
    fn claim(&self, cut: u64, followed: Option<&Followed>) -> u64 {
        // The same for every index, and read for the first that needs it: a
        // store without one pays nothing.
        let mut proven: Option<u64> = None;
        let mut covered = cut;
        self.registry.for_each_maintained(|key, health, held| {
            if !health.is_ready() && health.claim_once_built(cut) {
                return;
            }
            // An index without a record is folded by the carriers in force.
            let followed = followed.filter(|f| {
                f.carriers
                    .get(key)
                    .is_some_and(|c| held.is_none_or(|held| held.base.as_ref() == Some(c)))
            });
            let Some(followed) = followed else {
                covered = 0;
                return;
            };
            let reach = *proven.get_or_insert_with(|| self.proven_by(followed, cut));
            health.advance_indexed_hlc(reach);
            covered = covered.min(reach);
        });
        #[cfg(any(test, feature = "test-hooks"))]
        after_claim(cut);
        covered
    }

    /// Publish the claims builds left because they could not read the catalog
    /// they had to check them by: for an index filled under the carriers
    /// `followed` found in force, up to where they are proven to be.
    fn publish_left_claims(&self, followed: &Followed) {
        self.registry.for_each_maintained(|key, health, held| {
            let Some(left) = health.claim_left() else {
                return;
            };
            let filled_under = held.and_then(|held| held.base.as_ref());
            if filled_under.is_some() && filled_under == followed.carriers.get(key) {
                health.advance_indexed_hlc(self.proven_by(followed, left));
            }
        });
    }

    /// How far up to `cut` the carriers `followed` names are known to be the
    /// ones in force.
    fn proven_by(&self, followed: &Followed, cut: u64) -> u64 {
        // A commit timestamp, far below u64::MAX.
        let unseen_from = followed.through + 1;
        match self
            .engine
            .may_have_changed_since(Partition::Schema, unseen_from)
        {
            Ok(false) => cut,
            Ok(true) => cut.min(followed.through),
            Err(e) => {
                tracing::warn!(error = %e, "vector index worker cannot tell whether the catalog changed");
                cut.min(followed.through)
            }
        }
    }

    /// Bring the nodes behind `keys` into every index that covers them.
    fn fold(&self, keys: FxHashSet<Vec<u8>>, tier: &mut TierTrust) -> Result<(), String> {
        // A store without vector indexes pays no read for its commits.
        let definitions = self.registry.all_definitions();
        if definitions.is_empty() {
            return Ok(());
        }
        let mut ids: Vec<NodeId> = keys
            .iter()
            .filter_map(|key| coordinode_core::graph::node::decode_node_key(key))
            .filter(|(shard, _)| *shard == self.shard_id)
            .map(|(_, id)| id)
            .collect();
        if ids.is_empty() {
            return Ok(());
        }
        // In id order, which is creation order: the graph an insert order
        // builds (and the quantizer it calibrates) is then the same on every
        // member and every run, not the order a hash set happened to yield.
        ids.sort_unstable();
        // From before the nodes are read until their vectors are in the truth
        // tier: a repair of it, which has the set alone, reads the nodes
        // before this or finds the vectors stored. Let go before a graph is
        // written, whose locks never wait for a repair.
        let held = self.engine.hold_tree_set();
        let tree = self.engine.tree_id(Partition::VectorF32);
        let tier_state = tier.look(self.engine.repairs_begun(tree), || self.position.staged());
        let read = Transaction::new(&self.engine, None, Timestamp::ZERO, None);
        let records = LocalNodeStore
            .get_many(&read, self.shard_id, &ids)
            .map_err(|e| format!("read {} applied nodes: {e}", ids.len()))?;
        drop(read);
        let interner = self
            .fields
            .view()
            .map_err(|e| format!("read the field dictionary: {e}"))?;
        // Every index is reconciled against the record as it stands: a member
        // is upserted, and a node that left an index (deleted, relabelled,
        // stripped of its vector) is removed from it. Node ids are never
        // reused, and every later commit that touches the node is folded
        // again, so acting on the committed record never leaves an index
        // behind the data. The upserts of one index go in as one batch, which
        // a bulk load fills with every node of a statement.
        let mut batches = Vec::with_capacity(definitions.len());
        for def in &definitions {
            let field = interner.lookup(def.property());
            let nodes = ids.iter().copied().zip(&records);
            batches.push(self.settle_members(def, field, nodes, tier_state)?);
        }
        drop(held);
        drop(records);
        for batch in batches {
            self.write_members(batch)?;
        }
        Ok(())
    }

    /// Settle which of `nodes`, each with its record as it stands, are
    /// members of the index `def`, whose property is `field`: those that are
    /// none any more leave it, and the vectors of the others are stored in
    /// the truth tier and returned for its graph.
    fn settle_members<'d, 'r>(
        &self,
        def: &'d IndexDefinition,
        field: Option<u32>,
        nodes: impl Iterator<Item = (NodeId, &'r Option<NodeRecord>)>,
        tier_state: TierState,
    ) -> Result<MemberBatch<'d>, String> {
        let index = (def.label.as_str(), def.property());
        let (interpretations, revision) = self.interpretations_of(index.0, index.1)?;
        let mut batch = MemberBatch {
            def,
            revision,
            upserts: Vec::new(),
            gained: Vec::new(),
        };
        for (node_id, record) in nodes {
            let member = record.as_ref().and_then(|record| {
                let scope = interpretations.scope(&record.labels)?;
                let vector = crate::db::try_extract_vector(record.props.get(&field?)?)?;
                Some((scope, vector))
            });
            let Some((scope, vector)) = member else {
                self.drop_member(index, revision, node_id);
                continue;
            };
            // Recorded before it is inserted, so no search takes it for a
            // member of both meanwhile.
            if revision.is_some_and(|at| !self.registry.mark(index, at, node_id.as_raw(), scope)) {
                // The record moved on: its own pass writes the node.
                continue;
            }
            match scope {
                Some(Scope::Gained) => batch.gained.push((node_id, vector)),
                _ => batch.upserts.push((node_id, vector)),
            }
        }
        for vectors in [&mut batch.upserts, &mut batch.gained] {
            let stored = self
                .registry
                .store_vectors(index, vectors, tier_state)
                .map_err(|e| format!("store the vectors of index {def}: {e}"))?;
            if !stored {
                vectors.clear();
            }
        }
        Ok(batch)
    }

    /// Write what [`Self::settle_members`] found into the index's graph.
    fn write_members(&self, batch: MemberBatch<'_>) -> Result<(), String> {
        let MemberBatch {
            def,
            revision,
            upserts,
            gained,
        } = batch;
        let property = def.property();
        // The first vector of an index declared without a dimension landed
        // with the record of the one it took, which this member may not have
        // met yet. Known once taken, so no later batch reads it.
        if !upserts.is_empty() || !gained.is_empty() {
            coordinode_query::index::take_bound_dimension(&self.engine, &self.registry, def)
                .map_err(|e| format!("read the dimension index {def} took: {e}"))?;
        }
        // A write is refused before it commits a vector an index of a label
        // the node carries cannot take, so a refusal here is a store the
        // indexes cannot hold: the rebuild that follows reports it as the
        // index's offline reason.
        let refused = |e: AdmissionError| format!("index :{}({property}): {e}", def.label);
        self.registry
            .on_vectors_written(&def.label, property, upserts)
            .map_err(refused)?;
        // A write is held to a change from its publication on. One stored
        // before is folded here when the pass preparing the index has met its
        // vector already: the change is refused by it, and the index stays as
        // it is for the facts in force.
        if let Err(e) = self
            .registry
            .on_vectors_written(&def.label, property, gained)
            && !revision.is_some_and(|revision| {
                self.registry
                    .refuse_change((&def.label, property), revision, e)
            })
        {
            return Err(refused(e));
        }
        Ok(())
    }

    /// What the members of an index are judged by, and the revision of the
    /// index's record it is from.
    ///
    /// The interpretations the index holds as it is written, never a catalog
    /// read before: a change the worker has not followed yet leaves the
    /// members in the interpretation readers are answered with. An index
    /// without a record covers the carriers in force.
    fn interpretations_of(
        &self,
        label: &str,
        property: &str,
    ) -> Result<(Interpretations, Option<u64>), String> {
        if let Some((held, revision)) = self.registry.held_at(label, property) {
            return Ok((Interpretations::of(&held), Some(revision)));
        }
        let carriers = coordinode_query::index::membership::label_carriers(&self.engine, label)
            .map_err(|e| format!("read the carriers of :{label}: {e}"))?;
        Ok((Interpretations::In(carriers), None))
    }

    /// Take a node that is no member any more out of an index holding it.
    fn drop_member(&self, index: (&str, &str), revision: Option<u64>, node_id: NodeId) {
        let (label, property) = index;
        if !self.registry.holds(label, property, node_id) {
            return;
        }
        self.registry.on_vector_removed(label, property, node_id);
        if let Some(revision) = revision {
            self.registry.mark(index, revision, node_id.as_raw(), None);
        }
    }

    /// Rebuild every index from the store, since what changed is not known.
    fn rebuild(&self) -> Refilled {
        loop {
            match self.rebuild_once() {
                Some(refilled) => return refilled,
                // An owner took one of the indexes over (its DROP, a
                // cancel): the others are incomplete, so the rebuild runs
                // again over the indexes there are now.
                None if !self.stop.is_cancelled() => {}
                None => return Refilled::Failed,
            }
        }
    }

    /// One attempt at [`Self::rebuild`]; `None` when it was stopped: the
    /// worker is stopping, or an index was taken over.
    fn rebuild_once(&self) -> Option<Refilled> {
        // Every event numbered up to here is in the store the build reads.
        let covered = self.position.delivered();
        let definitions = self.registry.all_definitions();
        let interner = match self.fields.view() {
            Ok(view) => view,
            Err(e) => {
                tracing::error!(error = %e, "vector index worker cannot read the field dictionary");
                return Some(Refilled::Untouched(FollowError::of_dictionary(&e)));
            }
        };
        let mut members = Vec::with_capacity(definitions.len());
        for def in &definitions {
            let (Some((hnsw, health, tier)), Some(field_id)) = (
                self.registry.graph_to_fill(&def.label, def.property()),
                interner.lookup(def.property()),
            ) else {
                continue;
            };
            let carriers = match coordinode_query::index::membership::label_carriers(
                &self.engine,
                &def.label,
            ) {
                Ok(carriers) => carriers,
                Err(e) => {
                    tracing::error!(index = %def, error = %e, "vector index worker cannot read the carriers of its label");
                    return Some(Refilled::Untouched(FollowError::of_store(
                        "read the carriers",
                        &e,
                    )));
                }
            };
            members.push((def, (hnsw, tier), health, field_id, carriers));
        }
        drop(interner);
        if members.is_empty() {
            return Some(Refilled::Covered(covered));
        }
        // Whatever is stored now: an index whose last vector was deleted keeps
        // the dimension it took.
        for (def, ..) in &members {
            if let Err(e) =
                coordinode_query::index::take_bound_dimension(&self.engine, &self.registry, def)
            {
                tracing::error!(index = %def, error = %e, "vector index worker cannot read the dimension its index took");
                return Some(Refilled::Untouched(FollowError::of_store(
                    "read the dimension",
                    &e,
                )));
            }
        }
        // A build owning an index (the one its CREATE registered, started or
        // not) fills it under the carriers it read when it began: its last
        // fold would take out the members this rebuild inserts under the ones
        // in force now. It is stopped, and waited for, before anything here
        // writes the index, and one not yet started never starts; the index
        // is this rebuild's until it ends, so a DROP stops it in turn.
        let defs: Vec<&IndexDefinition> = members.iter().map(|(def, ..)| *def).collect();
        let claim = self.registry.claim_build(&defs, &self.stop);
        for (def, _, health, _, carriers) in &members {
            // Incomplete until the build hands it over again.
            health.report_rebuild_progress(0.0, 0);
            // Filled with these carriers' members alone from here.
            for (id, _) in self.registry.moved(&def.label, def.property()) {
                self.registry
                    .on_vector_removed(&def.label, def.property(), NodeId::from_raw(id));
            }
            self.registry
                .record_built(&def.label, def.property(), carriers.clone());
        }
        let targets: Vec<BuildTarget<'_>> = members
            .iter()
            .map(
                |(def, (hnsw, tier), health, field_id, carriers)| BuildTarget {
                    hnsw: hnsw.as_ref(),
                    health: health.as_ref(),
                    label: &def.label,
                    carriers: carriers.as_ref(),
                    field_id: *field_id,
                    tier: tier.as_ref(),
                },
            )
            .collect();
        tracing::info!(
            indexes = targets.len(),
            "vector index worker rebuilding from the store"
        );
        let outcome = VectorBuild {
            engine: &self.engine,
            token: claim.token(),
            shard_id: self.shard_id,
            targets: &targets,
        }
        .run();
        match outcome {
            Ok(BuildOutcome::Cancelled) => None,
            Ok(outcome) => {
                tracing::info!(?outcome, "vector index worker rebuild done");
                Some(Refilled::Covered(covered))
            }
            Err(reason) => {
                tracing::warn!(%reason, "vector index worker rebuild failed");
                for (_, _, health, _, _) in &members {
                    health.mark_offline(reason.clone());
                }
                Some(Refilled::Failed)
            }
        }
    }
}

/// Why a group of vectors is not in an index.
enum Unwritten {
    /// One the index cannot take.
    Refused(AdmissionError),
    /// The store failed to keep them.
    NotStored(String),
}

/// How rebuilding the indexes ended.
enum Refilled {
    /// Every index holds the store up to this event.
    Covered(u64),
    /// The field dictionary or a label's carriers could not be read: no
    /// index was touched, and each still answers as it did.
    Untouched(FollowError),
    /// The build failed, its indexes offline with the reason, or the worker
    /// is stopping.
    Failed,
}

/// The members a fold found for one index, with their vectors.
struct MemberBatch<'d> {
    def: &'d IndexDefinition,
    /// Of the index's record they were judged by; `None` without one.
    revision: Option<u64>,
    upserts: Vec<(NodeId, Vec<f32>)>,
    /// Members only a change being certified brings, apart: one the index
    /// cannot take is the change's to answer for.
    gained: Vec<(NodeId, Vec<f32>)>,
}

/// The interpretations of its label a fold judges a node's membership in an
/// index by.
enum Interpretations {
    /// The carriers in force alone: an index without a record of its own.
    In(Option<LabelCarriers>),
    /// What the index holds: its base and, while it follows a change of
    /// what a type implies, the candidate.
    Held {
        base: Option<LabelCarriers>,
        candidate: Option<Option<LabelCarriers>>,
    },
}

impl Interpretations {
    fn of(held: &Held) -> Self {
        Self::Held {
            base: held.base.clone().flatten(),
            candidate: held.candidate.as_ref().map(|(c, _)| c.clone()),
        }
    }

    /// Whether a node storing `stored` is a member, and if so, the one
    /// interpretation alone carrying it: `None` for not a member,
    /// `Some(None)` for one of both.
    fn scope(&self, stored: &[LabelId]) -> Option<Option<Scope>> {
        let carried = |c: &Option<LabelCarriers>| c.as_ref().is_some_and(|c| c.carried_by(stored));
        match self {
            Self::In(carriers)
            | Self::Held {
                base: carriers,
                candidate: None,
            } => carried(carriers).then_some(None),
            Self::Held {
                base,
                candidate: Some(candidate),
            } => match (carried(base), carried(candidate)) {
                (true, true) => Some(None),
                (true, false) => Some(Some(Scope::Retired)),
                (false, true) => Some(Some(Scope::Gained)),
                (false, false) => None,
            },
        }
    }
}

impl Worker {
    /// [`Self::sync_selections`], a failure logged and `None`. Searches stay
    /// exact after one, reading from the store what the indexes do not hold,
    /// and the next round or wake-up tries again. Whoever waits for an index
    /// to follow the change asks for one when the store could not be read,
    /// and only then: a scan whose vectors an index does not take would end
    /// the same way for every reader that asked for it.
    fn sync_selections_logged(&self) -> Option<Synced> {
        let synced = self.sync_selections().inspect_err(|e| {
            tracing::warn!(error = %e, "vector index worker could not follow a change of what a type implies");
        });
        match &synced {
            // Its rebuild says how the look ended.
            Ok(Synced { stale: true, .. }) => {}
            Ok(_) | Err(FollowError::Refused(_)) => self.registry.held_changes().looked(false),
            Err(FollowError::Unread(_)) => self.registry.held_changes().looked(true),
        }
        synced.ok()
    }

    /// The carriers of the label of each of `definitions`, in their order,
    /// and the certification moving them, all of one catalog state.
    fn read_catalog(&self, definitions: &[IndexDefinition]) -> Result<Catalog, FollowError> {
        use coordinode_query::index::membership::{
            CatalogMembership, implied_carriers_at, label_lookup_at,
        };
        #[cfg(any(test, feature = "test-hooks"))]
        if hook_fails(&LOOK_FAILS) {
            return Err(FollowError::Unread("the catalog is unavailable".into()));
        }
        // Taken before the snapshot, which therefore holds every commit at or
        // below it: on a member, an entry applied later can carry a commit
        // timestamp below the snapshot, never one below the complete cut.
        let through = self.engine.complete_cut().unwrap_or(0);
        // One catalog state for every index: the facts in force and the
        // candidates are never of two different commits.
        let (snapshot, _pin) = self.engine.pin_latest_snapshot();
        let mut carriers = Vec::with_capacity(definitions.len());
        // Read for the first label a change moves.
        let mut lookup: Option<Option<IndexDefinition>> = None;
        for def in definitions {
            let failed = |e: coordinode_modality::StoreError| {
                FollowError::of_store(&format!("read the carriers of :{}", def.label), &e)
            };
            let in_force = implied_carriers_at(
                &self.engine,
                snapshot,
                &def.label,
                &mut CatalogMembership::at(&self.engine, snapshot),
            )
            .map_err(failed)?;
            let candidate = implied_carriers_at(
                &self.engine,
                snapshot,
                &def.label,
                &mut CatalogMembership::candidates_at(&self.engine, snapshot),
            )
            .map_err(failed)?;
            let operation = match candidate.as_ref().or(in_force.as_ref()) {
                Some(moved) if candidate != in_force => {
                    if lookup.is_none() {
                        lookup = Some(label_lookup_at(&self.engine, snapshot).map_err(failed)?);
                    }
                    lookup
                        .as_ref()
                        .and_then(Option::as_ref)
                        .and_then(|lookup| lookup.proposed_operation(moved.label))
                }
                _ => None,
            };
            carriers.push(((in_force, candidate), operation));
        }
        Ok(Catalog { through, carriers })
    }

    /// Bring every index in line with the interpretations the catalog holds
    /// of its label: while a change of what a type implies is certified,
    /// keep the members of the candidate beside those in force; once it
    /// ended, bring them back to the one now in force. What the catalog said,
    /// and whether an index holds neither, which only a rebuild brings back.
    ///
    /// The catalog is read before any index is touched, and once more at
    /// once when that fails; a scan of the nodes is never repeated here.
    fn sync_selections(&self) -> Result<Synced, FollowError> {
        let definitions = self.registry.all_definitions();
        if definitions.is_empty() {
            return Ok(Synced {
                stale: false,
                followed: Followed {
                    through: 0,
                    carriers: FxHashMap::default(),
                },
            });
        }
        let catalog = read_again_if_unread(|| self.read_catalog(&definitions))?;
        let through = catalog.through;
        let mut rebuild = false;
        let mut carriers = FxHashMap::default();
        for (def, ((in_force, candidate), operation)) in definitions.iter().zip(catalog.carriers) {
            let property = def.property();
            carriers.insert((def.label.clone(), property.to_string()), in_force.clone());
            // An index without a record is filled by its own build.
            let Some((held, revision)) = self.registry.held_at(&def.label, property) else {
                continue;
            };
            let base_holds = held.base.as_ref() == Some(&in_force);
            let unchanged = base_holds && candidate == in_force && held.candidate.is_none();
            // A build owning the index, running or registered to start,
            // judges its members by the carriers it began with, and writes left to it are folded by
            // those: following a change beside it would leave the members
            // only the change carries to a build that never takes them, or
            // have its last fold take them out. The rebuild stops it first
            // and fills the index under the carriers in force; the change is
            // followed after it.
            if !unchanged && self.registry.is_building(def.generation) {
                rebuild = true;
                continue;
            }
            if candidate != in_force {
                // A change is certified: the index keeps both.
                if !base_holds {
                    // It holds neither: a rebuild writes it afresh.
                    rebuild = true;
                    continue;
                }
                self.follow_candidate(def, (&held, revision), (&in_force, &candidate), operation)?;
                continue;
            }
            match held.candidate {
                None if base_holds => {}
                // The change the index followed was put in force.
                Some((followed, true)) if followed == in_force => {
                    self.registry.settle_change(
                        (&def.label, property),
                        revision,
                        Scope::Retired,
                        in_force,
                    );
                }
                // It was withdrawn: the facts the index's base holds stay.
                Some(_) if base_holds => {
                    self.registry.settle_change(
                        (&def.label, property),
                        revision,
                        Scope::Gained,
                        in_force,
                    );
                }
                // The index holds facts the catalog has left, as on a member
                // that applied the change before following it: it follows
                // the change to the facts now in force from what it holds,
                // a read of those answering to the index's build policy
                // meanwhile, and settles it in the same pass.
                _ => match held.base.clone() {
                    // Built while the label had no identity, the index holds
                    // no member: its label gaining one (its first node) is
                    // no change to follow, and a rebuild writes it afresh.
                    Some(None) => rebuild = true,
                    Some(base) => {
                        if let Prepared::Refused(_, refused) =
                            self.prepare(def, revision, (&base, &in_force), None)?
                        {
                            // In force already: the rebuild meets the same
                            // vector and takes the index offline with it.
                            tracing::warn!(index = %def, error = %refused, "the vector index cannot follow a change in force");
                            rebuild = true;
                            continue;
                        }
                        if let Some((followed, revision)) =
                            self.registry.held_at(&def.label, property)
                            && followed.candidate == Some((in_force.clone(), true))
                        {
                            self.registry.settle_change(
                                (&def.label, property),
                                revision,
                                Scope::Retired,
                                in_force,
                            );
                        }
                    }
                    // The index holds nothing whole: a rebuild writes it
                    // afresh.
                    None => rebuild = true,
                },
            }
        }
        Ok(Synced {
            stale: rebuild,
            followed: Followed { through, carriers },
        })
    }

    /// Have the index of `def`, which holds the carriers in force and whose
    /// record is `held` at `revision`, keep those of a change being certified
    /// beside them. `operation` is the certification proving the change, if
    /// one does.
    ///
    /// Once per certification: one the index refused reads the nodes no more,
    /// and a later one of the same carriers, for which they may have been put
    /// right, reads them again.
    ///
    /// # Errors
    ///
    /// The store was not read, or the index refused a vector and there was no
    /// certification left to answer with it.
    fn follow_candidate(
        &self,
        def: &IndexDefinition,
        (held, revision): (&Held, u64),
        (in_force, candidate): (&Option<LabelCarriers>, &Option<LabelCarriers>),
        operation: Option<GenerationId>,
    ) -> Result<(), FollowError> {
        let index = (def.label.as_str(), def.property());
        let certified = self.registry.certified_at(index, revision);
        let followed = certified.map(|c| c.operation) == operation
            && held.candidate.as_ref().is_some_and(|(followed, prepared)| {
                followed == candidate
                    && (*prepared || certified.is_some_and(|c| c.refused.is_some()))
            });
        if followed {
            return Ok(());
        }
        let Prepared::Refused(revision, refused) =
            self.prepare(def, revision, (in_force, candidate), operation)?
        else {
            return Ok(());
        };
        if self.registry.refuse_change(index, revision, refused) {
            return Ok(());
        }
        Err(FollowError::Refused(format!(
            "index :{}({}): {refused}",
            index.0, index.1
        )))
    }

    /// Insert every stored member of `def`'s label only the candidate
    /// carries and record the ones only the facts in force carry, so
    /// searches under either leave the other's out; then record the index
    /// holding the candidate. Begun only while the index's record is at
    /// `revision`, and each later step only while it is at the revision the
    /// beginning set: a rebuild or another change meanwhile ends the pass.
    /// `operation` is the certification proving the change, if one does.
    ///
    /// A vector the index does not take ends the pass as
    /// [`Prepared::Refused`], apart from every failure to read the store.
    fn prepare(
        &self,
        def: &coordinode_query::index::IndexDefinition,
        revision: u64,
        (in_force, candidate): (&Option<LabelCarriers>, &Option<LabelCarriers>),
        operation: Option<GenerationId>,
    ) -> Result<Prepared, FollowError> {
        let property = def.property();
        // Read before the record says a change is followed, and once more at
        // once, as the catalog is.
        let interner = read_again_if_unread(|| {
            let view = self.fields.view();
            view.map_err(|e| FollowError::of_dictionary(&e))
        })?;
        let Some(guard) = self.registry.begin_change(
            (&def.label, property),
            revision,
            (in_force.clone(), candidate.clone()),
            operation,
        ) else {
            return Ok(Prepared::Ended);
        };
        let interpretations = Interpretations::Held {
            base: in_force.clone(),
            candidate: Some(candidate.clone()),
        };
        let Some(field) = interner.lookup(property) else {
            // No node holds the property: nothing to keep apart.
            self.registry
                .finish_change((&def.label, property), guard, None);
            return Ok(Prepared::Ended);
        };
        #[cfg(any(test, feature = "test-hooks"))]
        if hook_fails(&SCAN_FAILS) {
            return Err(FollowError::Unread("the nodes are unavailable".into()));
        }
        // A repair of the truth tier under way is waited for: what it takes
        // from the nodes is then no later than what the pass reads.
        let tier = self
            .registry
            .graph_to_fill(&def.label, property)
            .and_then(|(_, _, tier)| tier)
            .map(|tier| {
                let _held = self.engine.hold_tree_set();
                let rewrites = tier.rewrites();
                (tier, rewrites)
            });
        let read = Transaction::new(&self.engine, None, Timestamp::ZERO, None);
        let mut gained: Vec<(NodeId, Vec<f32>)> = Vec::new();
        // What an index without a dimension takes if the change comes into
        // force: the graph holds the others to the first.
        let mut dimension = None;
        let insert = |gained: &mut Vec<(NodeId, Vec<f32>)>| -> Result<(), Unwritten> {
            let gained = std::mem::take(gained);
            #[cfg(any(test, feature = "test-hooks"))]
            if !gained.is_empty() {
                before_gained_stored();
            }
            // What changed of a node since the pass read it is folded after,
            // if the worker is not stopped first: a repair since took the
            // nodes as they are now, and nothing older goes over its vectors.
            // The next look at the catalog begins the pass again.
            let stored = {
                let _held = self.engine.hold_tree_set();
                if tier
                    .as_ref()
                    .is_some_and(|(tier, before)| tier.rewrites() != *before)
                {
                    return Err(Unwritten::NotStored(
                        "the stored vectors were repaired while the nodes were read".to_string(),
                    ));
                }
                // Where a repair before the pass left another vector than the
                // graph has, the fold of the node's change is still to come,
                // and stores it.
                self.registry.store_vectors(
                    (&def.label, property),
                    &gained,
                    TierState::MatchesGraph,
                )
            };
            if stored.map_err(|e| Unwritten::NotStored(e.to_string()))? {
                self.registry
                    .on_vectors_written(&def.label, property, gained)
                    .map_err(Unwritten::Refused)?;
            }
            Ok(())
        };
        // What the index did not take, kept apart from what the visit it
        // ends fails with.
        let mut unwritten: Option<Unwritten> = None;
        // Set when the pass stops early, the worker stopping or the record
        // moving on: what it marked and inserted stays under a revision no
        // search answers the candidate with until a later pass finishes.
        let mut interrupted = false;
        let scanned =
            LocalNodeStore.for_each_in_shard(&read, self.shard_id, &mut |node_id, record| {
                let Some(Some(scope)) = interpretations.scope(&record.labels) else {
                    return Ok(());
                };
                let Some(vector) = record
                    .props
                    .get(&field)
                    .and_then(crate::db::try_extract_vector)
                else {
                    return Ok(());
                };
                if self.stop.is_cancelled()
                    || !self.registry.mark(
                        (&def.label, property),
                        guard,
                        node_id.as_raw(),
                        Some(scope),
                    )
                {
                    interrupted = true;
                    return Err(coordinode_modality::StoreError::Invariant(
                        "the pass was interrupted".to_string(),
                    ));
                }
                if scope == Scope::Gained {
                    dimension.get_or_insert(vector.len());
                    gained.push((node_id, vector));
                    if gained.len() >= BATCH
                        && let Err(e) = insert(&mut gained)
                    {
                        unwritten = Some(e);
                        return Err(coordinode_modality::StoreError::Invariant(
                            "a vector was not written".to_string(),
                        ));
                    }
                }
                Ok(())
            });
        drop(read);
        if interrupted {
            return Ok(Prepared::Ended);
        }
        if unwritten.is_none() {
            scanned.map_err(|e| {
                FollowError::of_store(&format!("scan the nodes of :{}", def.label), &e)
            })?;
            unwritten = insert(&mut gained).err();
        }
        match unwritten {
            Some(Unwritten::Refused(refused)) => return Ok(Prepared::Refused(guard, refused)),
            Some(Unwritten::NotStored(reason)) => {
                return Err(FollowError::Unread(format!(
                    "store the vectors of :{}({property}): {reason}",
                    def.label
                )));
            }
            None => {}
        }
        // Writes applied while the pass ran are folded under both
        // interpretations by this worker after it, and searches read them
        // from the store until then.
        self.registry
            .finish_change((&def.label, property), guard, dimension);
        Ok(Prepared::Ended)
    }
}

/// A step a test runs in the worker once it took a round of applied events
/// and before any of them reaches an index: while it blocks, the graphs stay
/// as they were and searches answer the round's nodes from the store.
#[cfg(any(test, feature = "test-hooks"))]
pub type FoldHook = Box<dyn FnOnce() + Send>;

/// The step [`FoldHook`] names, taken by the next round.
#[cfg(any(test, feature = "test-hooks"))]
pub static BEFORE_FOLD: parking_lot::Mutex<Option<FoldHook>> = parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn before_fold() {
    // Taken out first: the step may block until the test lets it go.
    let hook = BEFORE_FOLD.lock().take();
    if let Some(hook) = hook {
        hook();
    }
}

/// A step a test runs in the worker between its reading a group of the nodes
/// a change brings to an index and its storing their vectors, once.
#[cfg(any(test, feature = "test-hooks"))]
pub static BEFORE_GAINED_STORED: parking_lot::Mutex<Option<FoldHook>> =
    parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn before_gained_stored() {
    let hook = BEFORE_GAINED_STORED.lock().take();
    if let Some(hook) = hook {
        hook();
    }
}

/// Whether a look of the worker at the catalog fails, asked at each one while
/// it is set, as a catalog that cannot be read for a while fails it.
#[cfg(any(test, feature = "test-hooks"))]
pub type LookHook = Box<dyn FnMut() -> bool + Send>;

/// The answer [`LookHook`] names.
#[cfg(any(test, feature = "test-hooks"))]
pub static LOOK_FAILS: parking_lot::Mutex<Option<LookHook>> = parking_lot::Mutex::new(None);

/// The same for the scan of the nodes a change is prepared from, asked once
/// the index recorded that it follows the change.
#[cfg(any(test, feature = "test-hooks"))]
pub static SCAN_FAILS: parking_lot::Mutex<Option<LookHook>> = parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
pub(crate) fn hook_fails(hook: &parking_lot::Mutex<Option<LookHook>>) -> bool {
    hook.lock().as_mut().is_some_and(|fails| fails())
}

/// A step a test runs in the worker each time it raised the indexes'
/// freshness to a cut, given that cut, before it looks at the catalog or
/// takes another event.
#[cfg(any(test, feature = "test-hooks"))]
pub type ClaimHook = Box<dyn FnMut(u64) + Send>;

/// The step [`ClaimHook`] names, taken at every claim while it is set.
#[cfg(any(test, feature = "test-hooks"))]
pub static AFTER_CLAIM: parking_lot::Mutex<Option<ClaimHook>> = parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn after_claim(cut: u64) {
    // Taken out while it runs: it may block until the test lets it go.
    let hook = AFTER_CLAIM.lock().take();
    if let Some(mut hook) = hook {
        hook(cut);
        AFTER_CLAIM.lock().get_or_insert(hook);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
