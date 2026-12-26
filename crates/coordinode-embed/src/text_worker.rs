//! Full-text index maintenance from the applied commits.
//!
//! [`TextIndexWorker`] follows the entries this node applies (on an embedded
//! store without Raft, its local commits) and keeps every text index current
//! with the node records they wrote: a document is replaced when its node
//! holds the indexed text and removed when it no longer does (deleted,
//! relabelled, property removed or no longer a string). It works from what
//! has applied, so a statement that rolls back or a commit that is refused
//! never reaches an index, and every member, not only the one that ran the
//! statement, keeps its indexes current.
//!
//! The worker reads each record as it stands rather than the value the entry
//! carried, so a merge, a later write or a delete all reconcile the same way.
//! A partition replaced wholesale or a queue the worker fell behind on is
//! answered with a rebuild of every index from the store. After each fold or
//! rebuild the worker releases the events it covered; a search answers the
//! nodes of the events not released yet from the store (see
//! [`coordinode_query::index::IndexCoverage`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use coordinode_core::graph::intern::{FieldInterner, FieldRegistrar};
use coordinode_core::graph::node::{NodeId, decode_written_node};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_query::executor::runner::wall_clock_us;
use coordinode_query::index::membership::LabelCarriers;
use coordinode_query::index::selection::{BothCarriers, FollowError, Held, read_again_if_unread};
use coordinode_query::index::text_registry::{read_nodes, stored_texts};
use coordinode_query::index::{IndexCoverage, IndexDefinition, TextIndexRegistry};
use coordinode_storage::engine::applied::{
    AppliedEvent, AppliedPosition, AppliedStop, AppliedSubscription,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::transaction::Transaction;
use rustc_hash::FxHashSet;

/// Background thread that keeps this process's text indexes current with the
/// entries applied on this node.
pub struct TextIndexWorker {
    stop: Arc<AtomicBool>,
    /// Ends the worker's wait for the next applied entry.
    applied_stop: AppliedStop,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl TextIndexWorker {
    /// Spawn the worker on `applied`, a retained subscription to the Node
    /// partition opened before the indexes were last built from the store, so
    /// no applied entry falls between the two. It releases the events it has
    /// folded through `coverage`. `shard_id` is the shard whose node rows the
    /// indexes hold.
    pub fn spawn(
        engine: Arc<StorageEngine>,
        applied: AppliedSubscription,
        registry: Arc<TextIndexRegistry>,
        fields: Arc<dyn FieldRegistrar>,
        coverage: Arc<IndexCoverage>,
        shard_id: u16,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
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
            stop: Arc::clone(&stop),
        };
        let handle = std::thread::Builder::new()
            .name("text-applied-worker".to_string())
            .spawn(move || worker.run())
            .map_err(|e| tracing::error!(error = %e, "could not start the text index worker"))
            .ok();
        Self {
            stop,
            applied_stop,
            handle,
        }
    }

    /// Signal the worker to stop and wait for it to exit.
    pub fn shutdown(mut self) {
        self.stop_and_join();
    }

    fn stop_and_join(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.applied_stop.stop();
        if let Some(handle) = self.handle.take()
            && handle.join().is_err()
        {
            tracing::error!("the text index worker panicked");
        }
    }
}

impl Drop for TextIndexWorker {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

struct Worker {
    engine: Arc<StorageEngine>,
    applied: AppliedSubscription,
    /// How far the store's events were offered, read before a rebuild.
    position: AppliedPosition,
    registry: Arc<TextIndexRegistry>,
    /// Read afresh for each fold: an entry can carry a property registered
    /// after the worker started.
    fields: Arc<dyn FieldRegistrar>,
    coverage: Arc<IndexCoverage>,
    shard_id: u16,
    stop: Arc<AtomicBool>,
}

impl Worker {
    fn run(self) {
        tracing::info!("text index worker started");
        // Set while events the indexes do not hold are taken but unreleased:
        // releasing a later batch would release them too, so every round
        // rebuilds until one rebuild covers them.
        let mut behind = false;
        let mut refold_failed = false;
        // How often what could not be finished is tried again.
        let retry = self.engine.text_index_retry();
        // Most applied entries folded together, bounding how long one fold
        // holds the indexes' write locks and how much one commit carries.
        let batch = self.engine.text_index_batch();
        // Whether the indexes may hold other interpretations than the catalog
        // does: at the start, after a nudge, and after every rebuild, which
        // fills them for the facts in force and drops a change they followed.
        // Kept until a look at the catalog succeeds: the nudge that told of
        // the change is spent, and no other need come.
        let mut unfollowed = true;
        while !self.stop.load(Ordering::Acquire) {
            // Writes that keep coming never leave the queue empty, which is
            // when a wait looks at the nudge: one is taken here, between two
            // batches, before the look it asks for.
            if self.applied.take_nudge() || unfollowed {
                unfollowed = !self.sync_selections_logged();
            }
            // Asleep until an entry applies, a temporal node's indexed state
            // stops holding, or the worker is stopped.
            // After a failed refold the ended states stay due: wait a while
            // before the next attempt instead of spinning on them.
            let wait = match self.until_next_end() {
                Some(wait) if refold_failed => Some(wait.max(retry)),
                wait => wait,
            };
            // A reader left behind its last commit refuses searches until it
            // is caught up: this worker, the indexes' owner, retries it.
            let wait = if self.registry.any_lagging() {
                Some(wait.map_or(retry, |w| w.min(retry)))
            } else {
                wait
            };
            let Some(first) = self.applied.next(wait) else {
                if !self.stop.load(Ordering::Acquire) {
                    self.registry.catch_up_lagging();
                    // Woken for a change of what a type implies, or for
                    // ended temporal states: the next turn looks.
                    unfollowed = true;
                    refold_failed = self.refold_ended().is_err();
                }
                continue;
            };
            let mut keys: FxHashSet<Vec<u8>> = FxHashSet::default();
            let mut replaced = false;
            let mut last_seq = 0u64;
            let mut taken = 0usize;
            let mut event = Some(first);
            while let Some(current) = event {
                match current {
                    AppliedEvent::Keys {
                        seq, keys: written, ..
                    } => {
                        last_seq = last_seq.max(seq);
                        keys.extend(written.iter().cloned());
                    }
                    AppliedEvent::Replaced => replaced = true,
                }
                taken += 1;
                event = if taken < batch {
                    self.applied.try_next()
                } else {
                    None
                };
            }

            let folded = if replaced || behind {
                None
            } else {
                match self.fold(&keys) {
                    Ok(()) => Some(last_seq),
                    Err(e) => {
                        // The entries are applied and stay in the store;
                        // reading them all again is the one way not to drop
                        // these.
                        tracing::warn!(error = %e, "text index worker could not fold applied nodes; rebuilding");
                        None
                    }
                }
            };
            // A rebuild that fails may have refilled some of the indexes.
            unfollowed |= folded.is_none();
            let covered = folded.or_else(|| self.rebuild());
            // A failed rebuild releases nothing: searches keep answering those
            // nodes from the store until a later round's rebuild covers them.
            match covered {
                Some(seq) => {
                    behind = false;
                    self.coverage.release(seq);
                }
                None => behind = true,
            }
        }
        tracing::info!("text index worker stopped");
    }

    /// How long until the earliest indexed state of a temporal node stops
    /// holding; `None` (no limit) when none ends.
    fn until_next_end(&self) -> Option<Duration> {
        let end = self.registry.first_end()?;
        let now = wall_clock_us();
        // `now` is never negative, so a later `end` minus it cannot overflow.
        let wait = if end <= now { 0 } else { end - now };
        Some(Duration::from_micros(wait.unsigned_abs()))
    }

    /// Fold again the temporal nodes whose indexed state no longer holds now,
    /// with no write: valid time moved past the end of their state. Searches
    /// read such nodes from their timelines meanwhile, so this only keeps
    /// them from doing so for good.
    fn refold_ended(&self) -> Result<(), String> {
        let now = wall_clock_us();
        let mut ids: Vec<NodeId> = self
            .registry
            .definitions()
            .iter()
            .flat_map(|def| {
                def.properties
                    .iter()
                    .flat_map(|property| self.registry.outside(&def.label, property, now))
                    .collect::<Vec<_>>()
            })
            .collect();
        ids.sort_unstable();
        ids.dedup();
        self.fold_nodes(&ids).inspect_err(|e| {
            // A later wake-up tries again; searches stay exact meanwhile.
            tracing::warn!(error = %e, nodes = ids.len(), "text index worker could not refold ended states");
        })
    }

    /// Bring the documents of the nodes behind `keys` in line with their
    /// records in every text index.
    fn fold(&self, keys: &FxHashSet<Vec<u8>>) -> Result<(), String> {
        let mut ids: Vec<NodeId> = keys
            .iter()
            .filter_map(|key| decode_written_node(key))
            .filter(|(shard, _)| *shard == self.shard_id)
            .map(|(_, id)| id)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        self.fold_nodes(&ids)
    }

    /// Bring the documents of `ids` (sorted) in line with the store in every
    /// text index: a temporal node at its state valid now, with the interval
    /// that state holds over.
    fn fold_nodes(&self, ids: &[NodeId]) -> Result<(), String> {
        // A store without text indexes pays no read for its commits.
        let definitions = self.registry.definitions();
        if definitions.is_empty() || ids.is_empty() {
            return Ok(());
        }
        let read = Transaction::new(&self.engine, None, Timestamp::ZERO, None);
        let nodes = read_nodes(&read, self.shard_id, ids)?;
        let interner = self
            .fields
            .view()
            .map_err(|e| format!("read the field dictionary: {e}"))?;
        let now = wall_clock_us();
        for def in &definitions {
            for property in &def.properties {
                // Judged by the interpretations the index holds as it is
                // written, never by a catalog read before: a change the
                // worker has not followed yet leaves the documents in the
                // interpretation readers are answered with. A node without
                // text is taken out only if the index holds it, so writes to
                // other labels cost the index nothing.
                self.registry.apply_rows(
                    (&def.label, property),
                    &interner,
                    (&nodes, now),
                    None,
                    |held: &Held| {
                        // An index not built yet is written by its build.
                        if held.base.is_none() && held.candidate.is_none() {
                            return None;
                        }
                        Some((
                            held.base.clone().flatten(),
                            held.candidate.as_ref().map(|(c, _)| c.clone()),
                        ))
                    },
                )?;
            }
        }
        Ok(())
    }

    /// The carriers of `label` in force and with every published candidate
    /// put in force, both of the one catalog state `snapshot` reads.
    fn interpretations(
        &self,
        label: &str,
        snapshot: coordinode_storage::engine::StorageSnapshot,
    ) -> Result<BothCarriers, FollowError> {
        use coordinode_query::index::membership::{CatalogMembership, implied_carriers_at};
        let failed = |e: coordinode_modality::StoreError| {
            FollowError::of_store(&format!("read the carriers of :{label}"), &e)
        };
        let in_force = implied_carriers_at(
            &self.engine,
            snapshot,
            label,
            &mut CatalogMembership::at(&self.engine, snapshot),
        )
        .map_err(failed)?;
        let candidate = implied_carriers_at(
            &self.engine,
            snapshot,
            label,
            &mut CatalogMembership::candidates_at(&self.engine, snapshot),
        )
        .map_err(failed)?;
        Ok((in_force, candidate))
    }

    /// [`Self::sync_selections`], a failure logged: whether it succeeded.
    /// Searches stay exact after a failure, reading from the store what the
    /// indexes do not hold, and the next batch or wake-up tries again.
    /// Whoever waits for an index to follow the change asks for one when the
    /// store could not be read, and only then: a scan an index does not take
    /// would end the same way for every reader that asked for it.
    fn sync_selections_logged(&self) -> bool {
        let followed = self.sync_selections().inspect_err(|e| {
            tracing::warn!(error = %e, "text index worker could not follow a change of what a type implies");
        });
        let unread = matches!(followed, Err(FollowError::Unread(_)));
        self.registry.held_changes().looked(unread);
        followed.is_ok()
    }

    /// The field dictionary, and the carriers of the label of each of
    /// `definitions`, in their order, all of one catalog state.
    fn read_catalog(
        &self,
        definitions: &[IndexDefinition],
    ) -> Result<(FieldInterner, Vec<BothCarriers>), FollowError> {
        #[cfg(any(test, feature = "test-hooks"))]
        if crate::vector_worker::hook_fails(&LOOK_FAILS) {
            return Err(FollowError::Unread("the catalog is unavailable".into()));
        }
        let interner = self
            .fields
            .view()
            .map_err(|e| FollowError::of_dictionary(&e))?;
        // One catalog state for every index: the facts in force and the
        // candidates are never of two different commits.
        let (snapshot, _pin) = self.engine.pin_latest_snapshot();
        let carriers = definitions
            .iter()
            .map(|def| self.interpretations(&def.label, snapshot))
            .collect::<Result<_, _>>()?;
        Ok((interner, carriers))
    }

    /// Bring every index in line with the interpretations the catalog holds
    /// of its label: while a change of what a type implies is certified,
    /// keep the documents of the candidate beside those in force; once it
    /// ended, bring them back to the one now in force.
    ///
    /// The catalog is read before any index is touched, and once more at
    /// once when that fails; a scan of the nodes is never repeated here.
    fn sync_selections(&self) -> Result<(), FollowError> {
        let definitions = self.registry.definitions();
        if definitions.is_empty() {
            return Ok(());
        }
        let (interner, carriers) = read_again_if_unread(|| self.read_catalog(&definitions))?;
        for (def, (in_force, candidate)) in definitions.iter().zip(&carriers) {
            for property in &def.properties {
                self.sync_property(def, property, (in_force, candidate), &interner)?;
            }
        }
        Ok(())
    }

    /// Bring `def`'s index of `property` in line with the interpretations in
    /// force and certified; an index the registry does not hold is left.
    fn sync_property(
        &self,
        def: &coordinode_query::index::IndexDefinition,
        property: &str,
        (in_force, candidate): (&Option<LabelCarriers>, &Option<LabelCarriers>),
        interner: &coordinode_core::graph::intern::FieldInterner,
    ) -> Result<(), FollowError> {
        let Some((held, revision)) = self.registry.held_at(&def.label, property) else {
            return Ok(());
        };
        if candidate != in_force {
            return self.follow_candidate(
                def,
                property,
                &held,
                revision,
                (in_force, candidate),
                interner,
            );
        }
        self.settle_or_rebuild(def, property, &held, revision, in_force, interner)
    }

    /// A change is certified: the index keeps the documents of both the
    /// interpretation in force and the candidate.
    fn follow_candidate(
        &self,
        def: &coordinode_query::index::IndexDefinition,
        property: &str,
        held: &Held,
        revision: u64,
        (in_force, candidate): (&Option<LabelCarriers>, &Option<LabelCarriers>),
        interner: &coordinode_core::graph::intern::FieldInterner,
    ) -> Result<(), FollowError> {
        let base_holds = held.base.as_ref() == Some(in_force);
        let revision = if base_holds {
            revision
        } else {
            // Rebuilt under the facts in force, it follows the change in
            // this same pass: nothing else wakes the worker for it, and the
            // change waits for it.
            self.rebuild_plain(def, property, interner)?;
            match self.registry.held_at(&def.label, property) {
                Some((rebuilt, revision)) if rebuilt.base.as_ref() == Some(in_force) => revision,
                _ => return Ok(()),
            }
        };
        if held.candidate != Some((candidate.clone(), true)) || !base_holds {
            self.prepare(def, property, (in_force, candidate), revision, interner)?;
        }
        Ok(())
    }

    /// No change is certified: one the index followed is settled as put in
    /// force or withdrawn, and an index holding facts the catalog has left
    /// follows them to the facts in force or is written afresh.
    fn settle_or_rebuild(
        &self,
        def: &coordinode_query::index::IndexDefinition,
        property: &str,
        held: &Held,
        revision: u64,
        in_force: &Option<LabelCarriers>,
        interner: &coordinode_core::graph::intern::FieldInterner,
    ) -> Result<(), FollowError> {
        let base_holds = held.base.as_ref() == Some(in_force);
        match &held.candidate {
            None if base_holds => Ok(()),
            // The change the index followed was put in force.
            Some((followed, true)) if followed == in_force => {
                self.settle(def, property, (true, in_force), revision)
            }
            // It was withdrawn: the facts the index's base holds stay.
            Some(_) if base_holds => self.settle(def, property, (false, in_force), revision),
            // The index holds facts the catalog has left, as on a member
            // that applied the change before following it: it follows the
            // change to the facts now in force from what it holds, refusing
            // their readers as not ready rather than answering them from the
            // store, and settles it in the same pass.
            _ => match held.base.clone() {
                // Built while the label had no identity, the index holds no
                // document: its label gaining one (its first node) is no
                // change to follow, and readers are answered from the store
                // while it is written afresh.
                Some(None) => self.rebuild_plain(def, property, interner),
                Some(base) => {
                    self.prepare(def, property, (&base, in_force), revision, interner)?;
                    if let Some((followed, revision)) = self.registry.held_at(&def.label, property)
                        && followed.candidate == Some((in_force.clone(), true))
                    {
                        self.settle(def, property, (true, in_force), revision)?;
                    }
                    Ok(())
                }
                // The index holds nothing whole: it is written afresh.
                None => self.rebuild_plain(def, property, interner),
            },
        }
    }

    /// Rebuild `def`'s index of `property` from the store under the facts in
    /// force alone.
    fn rebuild_plain(
        &self,
        def: &coordinode_query::index::IndexDefinition,
        property: &str,
        interner: &coordinode_core::graph::intern::FieldInterner,
    ) -> Result<(), FollowError> {
        let mut unread = false;
        self.registry
            .rebuild_index(&def.label, property, |language| {
                stored_texts(
                    &self.engine,
                    self.shard_id,
                    interner,
                    &def.label,
                    (property, language),
                    wall_clock_us(),
                )
                .map_err(|e| {
                    unread = matches!(e, FollowError::Unread(_));
                    e.into()
                })
            })
            .map(drop)
            .map_err(|e| {
                if unread {
                    FollowError::Unread(e)
                } else {
                    FollowError::Refused(e)
                }
            })
    }

    /// Write every stored node of `def`'s label in its scope between the
    /// facts in force and the candidate (`interpretations`), a batch per
    /// commit so searches are never held up, and record the index prepared
    /// for the candidate. Searches under the facts in force leave the gained
    /// documents out meanwhile, so they stay exact while it runs.
    ///
    /// Begun only while the index's interpretations are at `revision`, the
    /// one the decision to prepare was read at, and each later step only
    /// while they are at the revision the beginning set: a rebuild or
    /// another change of them meanwhile ends the pass, however equal the
    /// interpretations it leaves.
    fn prepare(
        &self,
        def: &coordinode_query::index::IndexDefinition,
        property: &str,
        (in_force, candidate): (&Option<LabelCarriers>, &Option<LabelCarriers>),
        revision: u64,
        interner: &coordinode_core::graph::intern::FieldInterner,
    ) -> Result<(), FollowError> {
        use coordinode_query::index::text_registry::for_each_rows_batch;
        // Not prepared until the pass below wrote every node.
        let begun = self
            .registry
            .with_index_at(&def.label, property, Some(revision), |_, held| {
                *held = Held {
                    base: Some(in_force.clone()),
                    candidate: Some((candidate.clone(), false)),
                };
                Ok(())
            })
            .map_err(FollowError::Refused)?;
        let Some(((), guard)) = begun else {
            return Ok(());
        };
        #[cfg(any(test, feature = "test-hooks"))]
        while_preparing();
        let mut interrupted = false;
        let now = wall_clock_us();
        let batch = self.engine.text_index_batch();
        for_each_rows_batch(&self.engine, self.shard_id, batch, &mut |rows| {
            let wrote = self
                .registry
                .apply_rows(
                    (&def.label, property),
                    interner,
                    (rows, now),
                    Some(guard),
                    |_: &Held| Some((in_force.clone(), Some(candidate.clone()))),
                )
                .map_err(FollowError::Refused)?;
            if wrote {
                Ok(())
            } else {
                interrupted = true;
                Err(FollowError::Refused(
                    "the index changed while it was prepared".into(),
                ))
            }
        })
        .or_else(|e| if interrupted { Ok(()) } else { Err(e) })?;
        if interrupted {
            return Ok(());
        }
        // Writes applied while the pass ran are folded under both
        // interpretations by this worker after it, and searches read them
        // from the store until then.
        self.registry
            .with_index_at(&def.label, property, Some(guard), |_, held| {
                held.candidate = Some((candidate.clone(), true));
                Ok(())
            })
            .map_err(FollowError::Refused)?;
        Ok(())
    }

    /// Bring the documents of `def`'s label back to one interpretation once
    /// the change the index followed ended, in one step: put in force
    /// (`put_in_force`), the retired documents go and the gained ones count
    /// as shared; withdrawn, the other way round. The index then holds
    /// `in_force`, the facts now in force.
    ///
    /// Only while the index's interpretations are at `revision`, the one the
    /// decision to settle was read at: a rebuild, a re-registration or any
    /// other change of them since refuses it.
    fn settle(
        &self,
        def: &coordinode_query::index::IndexDefinition,
        property: &str,
        (put_in_force, in_force): (bool, &Option<LabelCarriers>),
        revision: u64,
    ) -> Result<(), FollowError> {
        use coordinode_search::tantivy::Scope;
        let dropped = if put_in_force {
            Scope::Retired
        } else {
            Scope::Gained
        };
        #[cfg(test)]
        settle_decided();
        self.registry
            .settle(
                (&def.label, property),
                dropped,
                revision,
                Held::built(in_force.clone()),
            )
            .map(drop)
            .map_err(FollowError::Refused)
    }

    /// Rebuild every index from the store, since what changed is not known;
    /// the event the rebuilt indexes cover, or `None` when one failed.
    fn rebuild(&self) -> Option<u64> {
        // Every event numbered up to here is in the store the scans read.
        let covered = self.position.delivered();
        let interner = match self.fields.view() {
            Ok(view) => view,
            Err(e) => {
                tracing::error!(error = %e, "text index worker cannot read the field dictionary");
                return None;
            }
        };
        let definitions = self.registry.definitions();
        tracing::info!(
            indexes = definitions.len(),
            "text index worker rebuilding from the store"
        );
        let mut failed = false;
        for def in &definitions {
            for property in &def.properties {
                let rebuilt = self
                    .registry
                    .rebuild_index(&def.label, property, |language| {
                        stored_texts(
                            &self.engine,
                            self.shard_id,
                            &interner,
                            &def.label,
                            (property, language),
                            wall_clock_us(),
                        )
                        .map_err(String::from)
                    });
                if let Err(e) = rebuilt {
                    tracing::warn!(error = %e, label = %def.label, property, "text index rebuild failed");
                    failed = true;
                }
            }
        }
        (!failed).then_some(covered)
    }
}

/// A step a test runs in the worker once it began preparing an index for a
/// change and before it wrote any node: what a test holding the
/// preparation back, or reading the index meanwhile, installs.
#[cfg(any(test, feature = "test-hooks"))]
pub type PrepareHook = Box<dyn FnOnce() + Send>;

/// The step [`PrepareHook`] names, taken by the next preparation.
#[cfg(any(test, feature = "test-hooks"))]
pub static WHILE_PREPARING: parking_lot::Mutex<Option<PrepareHook>> = parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn while_preparing() {
    let hook = WHILE_PREPARING.lock().take();
    if let Some(hook) = hook {
        hook();
    }
}

/// Whether a look of the worker at the catalog fails, asked at each one while
/// it is set, as a catalog that cannot be read for a while fails it.
#[cfg(any(test, feature = "test-hooks"))]
pub static LOOK_FAILS: parking_lot::Mutex<Option<crate::vector_worker::LookHook>> =
    parking_lot::Mutex::new(None);

/// A step a test runs once settling has decided what to drop and before it
/// drops anything: the window another thread's rebuild races it in.
#[cfg(test)]
type SettleHook = Box<dyn FnOnce() + Send>;

#[cfg(test)]
static SETTLE_DECIDED: parking_lot::Mutex<Option<SettleHook>> = parking_lot::Mutex::new(None);

#[cfg(test)]
fn settle_decided() {
    let hook = SETTLE_DECIDED.lock().take();
    if let Some(hook) = hook {
        hook();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
