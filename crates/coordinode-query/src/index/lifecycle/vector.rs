//! The build of a vector index declared without a dimension: the one vector
//! build with a catalog record, since it decides what the catalog keeps.
//!
//! Every member fills a graph of its own, and how that goes is told by the
//! index's health on that member alone. What the vectors stored before the
//! index say of its dimension is decided once, by whoever executes the
//! record: they have one, and the index takes it for good with the record's
//! publication; there are none, and the first commit to bring one gives it
//! ([`crate::index::dimension`]); or they have several, and the index is
//! withdrawn. A graph that cannot hold a vector for another reason (zero
//! under cosine) decides nothing here.
//!
//! No open transaction is waited for: one that commits after the index was
//! registered is judged by it, whenever it began.

use std::cell::{Cell, RefCell};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use coordinode_modality::{
    BuildFailure, BuildState, IndexBuildRecord, IndexStore as _, LocalIndexStore, LocalNodeStore,
    NodeStore as _, StoreError, takes_first_dimension,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::pending::{AwaitEnd, NodeScan};
use coordinode_storage::engine::transaction::Transaction;
use coordinode_vector::hnsw::VectorDomainError;

use super::{
    BuildEnvironment, BuildError, Concluded, Executed, Failure, IndexBuildOutcome,
    IndexBuildService, IndexDefinition, IndexState, Shared, Slot, Taken, begin_catalog_move,
    cannot_move_here, is_being_applied, is_contention, move_attempts, panic_message, text,
};
use crate::index::dimension::kept_dimension;
use crate::index::membership::{
    CatalogMembership, LabelCarriers, carriers_in_force, implied_carriers_at,
};
use crate::index::vector_build::{Survey, SurveyedDimension, member_vector};
use crate::index::{BuildClaim, BuildOutcome, BuildTarget, VectorBuild, VectorIndexRegistry};

impl IndexBuildService {
    /// Run the recorded build of `def`, a vector index declared without a
    /// dimension, on an executor of this process, which fills the graph
    /// `claim` owns in the same pass; `None` for one this member fills
    /// already. The claim comes back when an executor here has the build
    /// already, for a graph that one knows nothing of.
    ///
    /// # Errors
    ///
    /// The executor thread could not be started: the claim is let go and the
    /// build cancelled, which withdraws an index it was creating.
    pub fn submit_vector(
        &self,
        def: &IndexDefinition,
        claim: Option<BuildClaim>,
    ) -> Result<Option<BuildClaim>, String> {
        let handed = Arc::new(parking_lot::Mutex::new(claim));
        let taken = Arc::clone(&handed);
        let built = def.clone();
        let started = self.spawn(
            def.generation,
            Slot::Running { local: false },
            move |shared| {
                let claim = taken.lock().take();
                shared.execute_vector(&built, claim)
            },
        );
        match started {
            Ok(true) => Ok(None),
            Ok(false) => Ok(handed.lock().take()),
            Err(refused) => {
                // Let go before the cancellation, which waits for its owner.
                drop(handed.lock().take());
                Err(match self.cancel(def.generation) {
                    Ok(_) => refused,
                    Err(e) => {
                        self.shared.tell_unended_survey(def);
                        format!("{refused}; its build was not cancelled: {e}")
                    }
                })
            }
        }
    }

    /// The index `record` builds when it is a vector index declared without a
    /// dimension: its build runs by its definition ([`Self::resume_vector`]),
    /// every other one by its generation ([`Self::submit`]).
    pub(super) fn vector_to_survey(
        &self,
        record: &IndexBuildRecord,
    ) -> Result<Option<IndexDefinition>, StoreError> {
        #[cfg(test)]
        if index_read_fails() {
            return Err(StoreError::Invariant("the catalog is unavailable".into()));
        }
        Ok(LocalIndexStore::new(self.shared.env.engine())
            .load_definition(record.index)?
            .filter(|def| def.generation == record.generation && takes_first_dimension(def)))
    }

    /// [`Self::submit_vector`] for a build an earlier process or leader left
    /// unfinished. One whose executor cannot be started stays as recorded, for
    /// another attempt: nobody is there to be told that its index is
    /// withdrawn.
    pub(super) fn resume_vector(&self, def: IndexDefinition) -> Result<(), String> {
        self.spawn(
            def.generation,
            Slot::Running { local: false },
            move |shared| shared.execute_vector(&def, None),
        )
        .map(|_| ())
    }

    /// Record a build for every vector index declared without a dimension
    /// that has none and took no dimension either, as in a store restored
    /// from records: until one is ended, the catalog does not say what the
    /// vectors already stored allow. Such an index stands already, so one
    /// whose vectors differ is kept, failed.
    ///
    /// # Errors
    ///
    /// The catalog could not be read or written.
    pub(super) fn record_missing_surveys(&self) -> Result<(), String> {
        let env = self.shared.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        for listed in store.list_definitions().map_err(text)? {
            if !takes_first_dimension(&listed) {
                continue;
            }
            for () in move_attempts() {
                let Some((def, version)) = store.definition_versioned(listed.id).map_err(text)?
                else {
                    break;
                };
                if store.bound_dimension(def.id).map_err(text)?.is_some()
                    || store.load_build(def.generation).map_err(text)?.is_some()
                {
                    break;
                }
                let committed = {
                    let mut txn = begin_catalog_move(env);
                    store
                        .build_on_definition_txn(&mut txn, def.id, version)
                        .map_err(text)?;
                    let record =
                        IndexBuildRecord::accepted(def.id, def.generation, BuildFailure::Keep);
                    store.put_build_txn(&mut txn, &record, None).map_err(text)?;
                    env.commit_catalog(&mut txn)
                };
                match committed {
                    Ok(()) => break,
                    Err(e) if is_contention(&e) => {}
                    // The member that takes writes records it.
                    Err(e) if cannot_move_here(&e) => return Ok(()),
                    Err(e) => return Err(e.to_string()),
                }
            }
        }
        Ok(())
    }

    /// Have every vector index that took no dimension take the one of the
    /// vectors a restore loaded for it: a loaded node is judged by no index
    /// on its way in. One pass reads them for all such indexes.
    ///
    /// The build that created an index keeps its outcome, whatever the loaded
    /// vectors are; an index they do not fit is kept, failed, which is no
    /// error here.
    ///
    /// # Errors
    ///
    /// The catalog or the nodes could not be read, or the catalog not
    /// written.
    pub fn survey_restored_vectors(&self) -> Result<(), String> {
        let env = self.shared.env.as_ref();
        let engine = env.engine();
        let store = LocalIndexStore::new(engine);
        let fields = env.fields()?;
        let mut restored = Vec::new();
        for def in store.list_definitions().map_err(text)? {
            if takes_first_dimension(&def) && store.bound_dimension(def.id).map_err(text)?.is_none()
            {
                restored.push(Restored {
                    carriers: carriers_in_force(engine, &def.label).map_err(text)?,
                    field: fields.lookup(def.property()),
                    found: SurveyedDimension::None,
                    vectors: 0,
                    def,
                });
            }
        }
        if restored.iter().any(|index| index.field.is_some()) {
            // The restore waits for this pass: nothing stops it early.
            let _complete = LocalNodeStore
                .for_each_in_shard_at_snapshot(
                    engine,
                    None,
                    env.shard_id(),
                    &|| false,
                    &mut |_, _, record| {
                        for index in &mut restored {
                            let vector = index.field.and_then(|field| {
                                member_vector(index.carriers.as_ref(), field, record)
                            });
                            if let Some(vector) = vector {
                                index.vectors += 1;
                                index.found.meet(vector.len());
                            }
                        }
                        Ok(std::ops::ControlFlow::Continue(()))
                    },
                )
                .map_err(text)?;
        }
        for index in &restored {
            self.settle_restored(index)?;
        }
        Ok(())
    }

    /// Record what the loaded vectors say of `index`.
    fn settle_restored(&self, index: &Restored) -> Result<(), String> {
        let env = self.shared.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        for () in move_attempts() {
            let Some((mut def, version)) =
                store.definition_versioned(index.def.id).map_err(text)?
            else {
                return Ok(());
            };
            if store.bound_dimension(def.id).map_err(text)?.is_some() {
                return Ok(());
            }
            let unrecorded = store.load_build(def.generation).map_err(text)?.is_none();
            let committed = {
                let mut txn = begin_catalog_move(env);
                store
                    .build_on_definition_txn(&mut txn, def.id, version)
                    .map_err(text)?;
                let mut state = BuildState::Published;
                match index.found {
                    SurveyedDimension::None => {}
                    SurveyedDimension::One(dimension) => {
                        let dimension = kept_dimension(dimension).map_err(text)?;
                        match store.bind_dimension_txn(&mut txn, def.id, dimension) {
                            Err(e) if is_being_applied(&e) => continue,
                            staged => staged.map_err(text)?,
                        }
                    }
                    SurveyedDimension::Mixed(first, other) => {
                        state = BuildState::Failed {
                            reason: more_than_one(first, other),
                            cause: None,
                        };
                    }
                }
                // One an earlier load left failed stands again.
                let stands = match &state {
                    BuildState::Failed { reason, .. } => Some(IndexState::Failed {
                        reason: reason.clone(),
                    }),
                    _ if matches!(def.state, IndexState::Failed { .. }) => Some(IndexState::Ready),
                    _ => None,
                };
                if let Some(stands) = stands {
                    def.state = stands;
                    store.put_definition_txn(&mut txn, &def).map_err(text)?;
                }
                if unrecorded {
                    let mut record =
                        IndexBuildRecord::accepted(def.id, def.generation, BuildFailure::Keep);
                    record.indexed = index.vectors;
                    record.state = state;
                    store.put_build_txn(&mut txn, &record, None).map_err(text)?;
                }
                env.commit_catalog(&mut txn)
            };
            match committed {
                Ok(()) => return Ok(()),
                Err(e) if is_contention(&e) => {}
                Err(e) => return Err(e.to_string()),
            }
        }
        Err(format!(
            "the vector index '{}' kept changing while a restore settled its dimension",
            index.def
        ))
    }
}

/// How many of the next reads of the index an unfinished build is of fail, as
/// a catalog that cannot be read for a moment.
#[cfg(test)]
static INDEX_READS_FAILING: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
fn index_read_fails() -> bool {
    use core::sync::atomic::Ordering::SeqCst;
    INDEX_READS_FAILING
        .try_update(SeqCst, SeqCst, |left| left.checked_sub(1))
        .is_ok()
}

/// How one reading of the vectors stored for an index ended.
enum Surveyed {
    /// The build has an outcome.
    Concluded(Concluded),
    /// The outcome could not be recorded, and the build failed by that.
    Unpublished(Failure),
    /// Other nodes carry the label since: they are to be read.
    CarriersMoved,
    /// The process is closing, or the index was dropped.
    Stopped,
}

/// A vector index a restore loaded nodes under, which took no dimension.
struct Restored {
    def: IndexDefinition,
    carriers: Option<LabelCarriers>,
    /// `None` when no node holds its property.
    field: Option<u32>,
    found: SurveyedDimension,
    vectors: u64,
}

impl Shared {
    /// Take the build of `def`, survey the vectors stored for it, filling
    /// the graph here in the same pass when `claim`, or the registration this
    /// makes for a member that has none, owns it, and record the outcome.
    /// Every end wakes the commits waiting to know what the index takes.
    ///
    /// It takes no seat: a commit may be waiting for it, which a build of
    /// another index must not hold up.
    pub(super) fn execute_vector(
        self: &Arc<Self>,
        def: &IndexDefinition,
        claim: Option<BuildClaim>,
    ) -> Executed {
        self.set_phase(
            def.generation,
            super::BuildPhase::Indexing { indexed: None },
        );
        if let Some(registry) = self.env.vector_registry() {
            registry.survey_begins(def);
        }
        let executed = Executed::caught(|| {
            self.try_execute_vector(def, claim).unwrap_or_else(|e| {
                Executed::Outcome(IndexBuildOutcome::Failed(BuildError::Other(e)))
            })
        });
        if matches!(executed, Executed::Outcome(IndexBuildOutcome::Failed(_))) {
            self.tell_unended_survey(def);
        }
        if let Some(registry) = self.env.vector_registry() {
            // Dropped while it was taken: what this executor registered after
            // the drop took its own registration out goes too.
            if matches!(
                LocalIndexStore::new(self.env.engine()).load_definition(def.id),
                Ok(None)
            ) {
                registry.unregister_index(def.id);
            }
            registry.held_changes().changed();
        }
        executed
    }

    /// Refuse the commits waiting for the survey of `def` when its executor
    /// failed without ending its record, for a catalog it could not read or
    /// write: nothing here ends it before it is taken up again.
    pub(super) fn tell_unended_survey(&self, def: &IndexDefinition) {
        // A record that cannot be read tells the waiters no outcome either.
        let ended = LocalIndexStore::new(self.env.engine())
            .load_build(def.generation)
            .is_ok_and(|read| read.is_none_or(|(record, _)| record.state.is_terminal()));
        if !ended && let Some(registry) = self.env.vector_registry() {
            registry.survey_unended(def);
        }
    }

    fn try_execute_vector(
        self: &Arc<Self>,
        def: &IndexDefinition,
        claim: Option<BuildClaim>,
    ) -> Result<Executed, String> {
        let Some(registry) = self.env.vector_registry() else {
            return Err(format!("this member keeps no vector index for '{def}'"));
        };
        let taken = match self.take(def.generation) {
            Ok(Ok(taken)) => taken,
            other => {
                // Its outcome is another's to reach, or reached. This
                // member's graph is still to be filled, unless the index went.
                let gone = matches!(
                    other,
                    Ok(Err(Executed::Outcome(
                        IndexBuildOutcome::Failed(_) | IndexBuildOutcome::Cancelled
                    )))
                );
                if other.is_err() {
                    // Before the graph is filled, which a commit does not
                    // wait for.
                    self.tell_unended_survey(def);
                }
                if let Some(claim) = claim.filter(|_| !gone) {
                    self.fill_graph(registry, def, claim, None);
                }
                return other.and_then(|taken| match taken {
                    Err(executed) => Ok(executed),
                    Ok(_) => Err("a build taken was not executed".to_string()),
                });
            }
        };
        match self.survey(registry, &taken, claim) {
            // The claim is let go by now: ending the build for good may wait
            // for whatever fills the graph.
            Ok(Some(Ok(concluded))) => match concluded {
                Concluded::Landed(_) => Ok(Executed::Outcome(IndexBuildOutcome::Published {
                    indexed: None,
                })),
                Concluded::Ended(outcome) => Ok(Executed::Outcome(outcome)),
                Concluded::Lost => Ok(Executed::Lost),
                Concluded::Moved => self.lost_to_mover(def.generation, taken.token),
            },
            Ok(Some(Err(failure))) => self.settle_failure(def.generation, &taken, failure),
            Ok(None) if self.stopping.load(core::sync::atomic::Ordering::Acquire) => {
                // The record stays running, for the next process to take.
                Ok(Executed::Lost)
            }
            // The index was dropped.
            Ok(None) => self.lost_to_mover(def.generation, taken.token),
            Err(reason) => self.fail(def.generation, &taken, survey_failed(def, &reason)),
        }
    }

    /// Survey the vectors stored for the index `taken` names and conclude
    /// with what they have, or with the failure recorded for a conclusion the
    /// catalog did not take; `None` when stopped first.
    ///
    /// # Errors
    ///
    /// Why the build cannot publish the index.
    fn survey(
        self: &Arc<Self>,
        registry: &VectorIndexRegistry,
        taken: &Taken,
        claim: Option<BuildClaim>,
    ) -> Result<Option<Result<Concluded, Failure>>, String> {
        let env = self.env.as_ref();
        let engine = env.engine();
        let def = &taken.def;
        let field = env
            .fields()?
            .lookup(def.property())
            .ok_or_else(|| format!("property '{}' has no field binding", def.property()))?;
        // Registered here before any vector is read, and followed since the
        // build was taken, so every commit admitted from here on is judged by
        // the index.
        let mut claim = match claim {
            Some(claim) => Some(claim),
            None => register_unknown(env, registry, def)?,
        };
        loop {
            crate::index::dimension::judge_by_registered(engine, &def.label);
            match self.survey_carriers(registry, taken, field, claim.take())? {
                Surveyed::Concluded(concluded) => return Ok(Some(Ok(concluded))),
                Surveyed::Unpublished(failure) => return Ok(Some(Err(failure))),
                Surveyed::Stopped => return Ok(None),
                // What was met was met for other nodes: a commit let through
                // by it and not admitted yet is judged again.
                Surveyed::CarriersMoved => registry.survey_begins(def),
            }
        }
    }

    /// Read the vectors of the nodes that carry the label of the index
    /// `taken` names as the catalog now has it, and conclude with them.
    fn survey_carriers(
        self: &Arc<Self>,
        registry: &VectorIndexRegistry,
        taken: &Taken,
        field: u32,
        claim: Option<BuildClaim>,
    ) -> Result<Surveyed, String> {
        let env = self.env.as_ref();
        let engine = env.engine();
        let def = &taken.def;
        let carriers = carriers_in_force(engine, &def.label).map_err(text)?;
        // The commits admitted before are waited for, not the transactions
        // open: what lands of them is in the snapshots read below.
        let admitted = engine.snapshot_boundary();
        match engine.pending_commits().await_scan_complete_at(
            admitted,
            engine.view_scope(),
            NodeScan {
                trees: &LocalNodeStore::row_trees(engine),
                prefix: None,
            },
            None,
            &self.stopping,
        ) {
            Ok(_) => {}
            Err(AwaitEnd::Stopped) => return Ok(Surveyed::Stopped),
            Err(AwaitEnd::TimedOut(_)) => {
                return Err("a commit admitted before the index is still in flight".to_string());
            }
        }

        let found = Cell::new(SurveyedDimension::None);
        let concluded: RefCell<Option<Surveyed>> = RefCell::new(None);
        let met = |dimension| registry.survey_met(def, dimension);
        let conclude = |surveyed, vectors| {
            found.set(surveyed);
            if matches!(surveyed, SurveyedDimension::Mixed(..)) {
                return false;
            }
            let ended = self
                .publish_surveyed(registry, taken, carriers.as_ref(), (surveyed, vectors))
                .unwrap_or_else(|reason| {
                    // Recorded, and the waiting commits told, before the graph
                    // is built on, as an outcome is: they do not wait for it.
                    let failure =
                        self.record_failure(def.generation, taken, survey_failed(def, &reason));
                    if failure.concluded.is_err() {
                        self.tell_unended_survey(def);
                    }
                    registry.held_changes().changed();
                    Surveyed::Unpublished(failure)
                });
            // The graph is this member's to fill while the index stands,
            // whoever ended its build; filled for carriers that moved since,
            // it follows them as any other does. A build the catalog took no
            // outcome of leaves the index standing too, and whoever takes it
            // up again may be another member, or find it registered here:
            // neither fills this graph.
            let stands = match &ended {
                Surveyed::CarriersMoved | Surveyed::Concluded(Concluded::Landed(_)) => true,
                Surveyed::Concluded(concluded) => concluded.leaves_the_index(),
                Surveyed::Unpublished(failure) => failure
                    .concluded
                    .as_ref()
                    .map_or(true, Concluded::leaves_the_index),
                Surveyed::Stopped => false,
            };
            *concluded.borrow_mut() = Some(ended);
            stands
        };
        let survey = Survey::new(&met, &conclude);
        if let Some(claim) = claim {
            self.fill_graph(registry, def, claim, Some((&survey, carriers.as_ref())));
        }
        // Not concluded by the graph's build, which another owner took over,
        // which failed, or which this member did not run: read for itself.
        if concluded.borrow().is_none() && !matches!(found.get(), SurveyedDimension::Mixed(..)) {
            let stopped = || {
                // Gone from the registry alone is not dropped: a restore
                // registers every index again. An unread catalog stops
                // nothing, the conclusion reads it anyway.
                self.stopping.load(core::sync::atomic::Ordering::Acquire)
                    || (registry.dimension_of(def.id).is_none()
                        && matches!(
                            LocalIndexStore::new(engine).load_definition(def.id),
                            Ok(None)
                        ))
            };
            catch_unwind(AssertUnwindSafe(|| {
                survey.read_stored(engine, env.shard_id(), (carriers.as_ref(), field), &stopped)
            }))
            .map_err(|panic| panic_message(&*panic))?
            .map_err(text)?;
        }
        if let SurveyedDimension::Mixed(first, other) = found.get() {
            return Err(more_than_one(first, other));
        }
        Ok(concluded.into_inner().unwrap_or(Surveyed::Stopped))
    }

    /// End the build `taken` holds with what its survey found: one commit
    /// publishes the record and, over stored vectors, fixes the dimension.
    /// The definition is not written: which index it is did not change.
    ///
    /// Only while the label is still carried by `carriers`, whose nodes were
    /// read: a change of what a type implies that lands first brings the
    /// index nodes this survey left out, and one still on its way finds the
    /// index when it lands ([`stand_by_carriers`]).
    fn publish_surveyed(
        &self,
        registry: &VectorIndexRegistry,
        taken: &Taken,
        carriers: Option<&LabelCarriers>,
        (surveyed, vectors): (SurveyedDimension, u64),
    ) -> Result<Surveyed, String> {
        let engine = self.env.engine();
        let store = LocalIndexStore::new(engine);
        let taken_dimension = match surveyed {
            SurveyedDimension::One(dimension) => Some(dimension),
            _ => None,
        };
        let dimension = taken_dimension
            .map(kept_dimension)
            .transpose()
            .map_err(text)?;
        let mut moved = false;
        let concluded = self.conclude(taken.def.generation, taken, |txn, record, current| {
            if !stand_by_carriers(engine, txn, &current.label, carriers)? {
                moved = true;
                return Err(StoreError::Invariant(
                    "the nodes the index covers changed while they were read".to_string(),
                ));
            }
            record.state = BuildState::Published;
            record.indexed = vectors;
            match dimension {
                Some(dimension) => store.bind_dimension_txn(txn, current.id, dimension),
                None => Ok(()),
            }
        });
        if moved {
            return Ok(Surveyed::CarriersMoved);
        }
        let concluded = concluded?;
        // The commits waiting for this are woken here, before the graph is
        // built on: they need the catalog's answer, not the graph.
        if let (Concluded::Landed(_), Some(dimension)) = (&concluded, taken_dimension) {
            registry.take_dimension(taken.def.id, dimension);
        }
        registry.held_changes().changed();
        Ok(Surveyed::Concluded(concluded))
    }

    /// Fill the graph `claim` owns from the store, telling `survey` what is
    /// read of the nodes carrying the label by the carriers with it, and let
    /// the claim go. How it ends is told by the index's health on this member
    /// and by nothing else.
    fn fill_graph(
        &self,
        registry: &VectorIndexRegistry,
        def: &IndexDefinition,
        claim: BuildClaim,
        survey: Option<(&Survey<'_>, Option<&LabelCarriers>)>,
    ) {
        let (label, property) = (def.label.as_str(), def.property());
        let (Some(hnsw), Some(health)) = (
            registry.get(label, property),
            registry.health_handle(label, property),
        ) else {
            return;
        };
        let filled = catch_unwind(AssertUnwindSafe(|| -> Result<BuildOutcome, String> {
            let env = self.env.as_ref();
            let field_id = env
                .fields()?
                .lookup(property)
                .ok_or_else(|| format!("property '{property}' has no field binding"))?;
            let carriers = match survey {
                Some((_, carriers)) => carriers.cloned(),
                None => carriers_in_force(env.engine(), label).map_err(text)?,
            };
            if claim.token().is_cancelled() {
                return Ok(BuildOutcome::Cancelled);
            }
            // The graph is filled with these carriers' members, the
            // interpretation it answers with.
            registry.record_built(label, property, carriers.clone());
            let build = VectorBuild {
                engine: env.engine(),
                token: claim.token(),
                shard_id: env.shard_id(),
                targets: &[BuildTarget {
                    hnsw: hnsw.as_ref(),
                    health: health.as_ref(),
                    label,
                    carriers: carriers.as_ref(),
                    field_id,
                }],
            };
            match survey {
                Some((survey, _)) => build.run_surveying(survey),
                None => build.run(),
            }
        }));
        match filled {
            Ok(Ok(outcome)) => tracing::info!(index = %def, ?outcome, "vector index build ended"),
            Ok(Err(reason)) => health.mark_offline(reason),
            Err(panic) => health.mark_offline(panic_message(&*panic)),
        }
        // Let go first: a look finding the index still owned by a build takes
        // it for one to be rebuilt after a change.
        drop(claim);
        if health.claim_left().is_some() {
            registry.held_changes().look();
        }
    }
}

impl Concluded {
    /// Whether the index stands after a move of its build that did not land:
    /// another mover published it, or has the build.
    fn leaves_the_index(&self) -> bool {
        matches!(
            self,
            Self::Lost | Self::Ended(IndexBuildOutcome::Published { .. })
        )
    }
}

/// The error of the build of `def` whose survey ended by `reason`.
fn survey_failed(def: &IndexDefinition, reason: &str) -> BuildError {
    BuildError::Other(format!("build index '{def}': {reason}"))
}

/// Why an index cannot hold stored vectors of the dimensions `first` and
/// `other`.
fn more_than_one(first: usize, other: usize) -> String {
    format!(
        "its stored vectors have more than one dimension: {}",
        VectorDomainError::DimensionMismatch {
            left: other,
            right: first,
        }
    )
}

/// Have the catalog commit `txn` land only while `label` is carried by
/// `carriers`; `false`, nothing staged, when it no longer is. A change of
/// them being certified has its record written again as it is: its last move,
/// which may have listed the indexes it settles before this one was one of
/// them, lists them once more.
fn stand_by_carriers(
    engine: &StorageEngine,
    txn: &mut Transaction<'_>,
    label: &str,
    carriers: Option<&LabelCarriers>,
) -> Result<bool, StoreError> {
    let store = LocalIndexStore::new(engine);
    // The lookup and the carriers of one state: every change of them moves
    // the lookup's record in the same commit.
    let (snapshot, _pin) = engine.pin_latest_snapshot();
    let mut membership = CatalogMembership::at(engine, snapshot);
    let now = implied_carriers_at(engine, snapshot, label, &mut membership)?;
    if now.as_ref() != carriers {
        return Ok(false);
    }
    let Some(lookup) = store.label_lookup()? else {
        return Ok(true);
    };
    let Some((lookup, version)) = store.definition_versioned_at(snapshot, lookup.id)? else {
        return Ok(true);
    };
    store.build_on_definition_txn(txn, lookup.id, version)?;
    let proposed = membership
        .label_id(label)?
        .and_then(|label| lookup.proposed_operation(label));
    if let Some(operation) = proposed
        && let Some((record, version)) = store.load_certification(operation)?
        && !record.state.is_terminal()
    {
        store.put_certification_txn(txn, &record, Some(version))?;
    }
    Ok(true)
}

/// Register `def` for a build where this member has not yet, as one that came
/// to lead before it followed the index in: the claim of the graph to fill,
/// `None` when it is registered.
fn register_unknown(
    env: &dyn BuildEnvironment,
    registry: &VectorIndexRegistry,
    def: &IndexDefinition,
) -> Result<Option<BuildClaim>, String> {
    let fields = env.fields()?;
    let (Some(label), Some(property)) = (fields.lookup(&def.label), fields.lookup(def.property()))
    else {
        return Err("its names have no field binding".to_string());
    };
    Ok(registry.register_for_build(def.clone(), registry.tier_handle(label, property)))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
