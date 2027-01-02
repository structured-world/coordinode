//! Certification of label candidates, on the same executors, seats, records
//! and moves as index builds.
//!
//! The candidate definitions a publication changes are published in their
//! labels' schemas beside the facts in force, with one certification for
//! all of them admitted in the same commit. That commit drains or refuses
//! every writer still on its way under the revision before
//! (`CandidatePublished`), and writers from then on are held to both
//! (`CandidateAdmits`), so the executor checks the stored nodes against the
//! candidates in one pass, with nothing written under the old facts alone
//! still to land. Its last move puts in force every candidate the stored nodes
//! satisfy and withdraws the others, leaving their facts in force
//! untouched, in one commit conditioned on the record still being its own
//! and on each label's schema as it read it.

use coordinode_modality::{
    BuildState, IndexStore as _, LocalIndexStore, LocalSchemaStore, PartState, SchemaStore as _,
    StoreError,
};

use super::{
    BuildError, BuildPhase, Executed, GenerationId, IndexBuildOutcome, IndexBuildService, Shared,
    Slot, begin_catalog_move, cannot_move_here, is_being_applied, is_contention, move_attempts,
    next_token, terminal_outcome, text,
};

mod gained;

use gained::{GainedDimension, GainedDimensions};

/// The longest a certification waiting for search indexes sleeps without a
/// change of what they hold: every change and the service's stop wake it
/// sooner, so this only bounds a wake-up lost to a worker that failed.
const SEARCH_RECHECK: core::time::Duration = core::time::Duration::from_secs(30);

/// The labels a certification refuses, each with why, and the typed refusal
/// that refused them all, when there is one.
#[derive(Default)]
struct Refusals {
    labels: Vec<(String, String)>,
    cause: Option<coordinode_modality::FailureCause>,
}

impl Refusals {
    /// Every label of the change `labels`, which a search index refused.
    fn by_index(labels: &[String], why: &str) -> Self {
        Self {
            cause: None,
            labels: labels
                .iter()
                .map(|label| {
                    (
                        label.clone(),
                        format!("the definition of :{label} is not put in force: {why}"),
                    )
                })
                .collect(),
        }
    }
}

/// What this member's search indexes made of a change being certified.
enum SearchIndexes {
    /// Each answers readers of the facts in force and of the candidates.
    Prepared,
    /// One cannot take a node the change would bring it, and why.
    Refused(String),
    /// The process is closing.
    Closing,
}

impl IndexBuildService {
    /// Run the certification `generation` on an executor of this process,
    /// unless one already has it. [`Self::wait`] reports its outcome:
    /// `Published` when every candidate was put in force, `Failed` naming
    /// the labels whose candidate was refused (the others were put in force;
    /// the record tells which).
    ///
    /// # Errors
    ///
    /// The executor thread could not be started.
    pub fn submit_certification(&self, generation: GenerationId) -> Result<(), String> {
        self.spawn(generation, Slot::Running { local: false }, move |shared| {
            shared.certify(generation)
        })
        .map(|_| ())
    }

    /// Cancel the certification `generation`: its candidates are withdrawn,
    /// the facts in force stay, and what it kept apart in the indexes is
    /// folded back before this returns. `false` when it already had an
    /// outcome or no certification has the number.
    ///
    /// # Errors
    ///
    /// A storage failure, a commit failure other than a conflict, or moves
    /// kept winning for [`super::MOVE_PATIENCE`]. Also when it is cancelled
    /// and what it kept apart was not folded back within
    /// [`super::IndexBuildConfig::older_transactions_wait`]: the error says
    /// so, and the fold goes on without the caller.
    pub fn cancel_certification(&self, generation: GenerationId) -> Result<bool, String> {
        let env = self.shared.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        let page_bytes = self.shared.config.read().maintenance_page_bytes;
        let held = self.shared.hold_folds();
        'moves: for () in move_attempts() {
            let Some((mut record, version)) = store.load_certification(generation).map_err(text)?
            else {
                return Ok(false);
            };
            if record.state.is_terminal() {
                return Ok(false);
            }
            record.state = BuildState::Cancelled;
            // Every candidate is withdrawn: none was put in force.
            record.refused = record
                .labels
                .iter()
                .map(|label| {
                    (
                        label.clone(),
                        format!("the certification of :{label} was cancelled"),
                    )
                })
                .collect();
            let committed = {
                let mut txn = begin_catalog_move(env);
                store
                    .put_certification_txn(&mut txn, &record, Some(version))
                    .map_err(text)?;
                for label in &record.labels {
                    match stage_withdrawal(env.engine(), &mut txn, label, generation) {
                        Err(e) if is_being_applied(&e) => continue 'moves,
                        staged => staged.map_err(text)?,
                    }
                }
                match gained::stage_none_gained(env.engine(), &mut txn, generation) {
                    Err(e) if is_being_applied(&e) => continue,
                    staged => staged.map_err(text)?,
                }
                stage_selection_conclusion(
                    env.engine(),
                    &mut txn,
                    generation,
                    PartState::Withdrawn,
                    page_bytes,
                )
                .map_err(text)?;
                env.commit_catalog(&mut txn)
            };
            match committed {
                Ok(()) => {
                    refresh_lookup(env, generation, page_bytes).map_err(text)?;
                    // The fold is what is waited for now.
                    drop(held);
                    let wait = self.shared.config.read().older_transactions_wait;
                    let until = std::time::Instant::now() + wait;
                    let left = self
                        .shared
                        .await_parts_folded(&|p| p.operation == generation, until, None)
                        .map_err(text)?;
                    return match left {
                        None => Ok(true),
                        Some(why) => Err(format!(
                            "the certification {} is cancelled, and what it kept apart in the \
                             indexes is not folded back yet: {why}",
                            generation.as_raw()
                        )),
                    };
                }
                Err(e) if is_contention(&e) => continue,
                Err(e) => return Err(e.to_string()),
            }
        }
        Err(format!(
            "the certification {} kept moving under the cancellation",
            generation.as_raw()
        ))
    }

    /// The certification records without an outcome, submitted to executors
    /// of this process, as after a restart.
    pub(super) fn resume_certifications(&self) -> Result<Vec<GenerationId>, String> {
        let store = LocalIndexStore::new(self.shared.env.engine());
        let mut resumed = Vec::new();
        for record in store.list_certifications().map_err(text)? {
            if !record.state.is_terminal() {
                self.submit_certification(record.generation)?;
                resumed.push(record.generation);
            }
        }
        // Parts a concluded change left before the last close: an open waits
        // for none of them.
        self.shared.request_fold()?;
        Ok(resumed)
    }
}

/// The waiter's view of the certification `generation` as its record has
/// it: `None` while it runs or when no certification has the number.
pub(super) fn certification_outcome(
    store: &LocalIndexStore<'_>,
    generation: GenerationId,
) -> Result<Option<Option<IndexBuildOutcome>>, StoreError> {
    Ok(store
        .load_certification(generation)?
        .map(|(record, _)| terminal_outcome(&record.state)))
}

impl Shared {
    /// Take the certification `generation`, prove the stored nodes and put
    /// each candidate in force or withdraw it.
    fn certify(self: &std::sync::Arc<Self>, generation: GenerationId) -> Executed {
        let _seat = self.seat(generation);
        if self.stopping.load(core::sync::atomic::Ordering::Acquire) {
            return Executed::Lost;
        }
        self.try_certify(generation)
            .unwrap_or_else(|e| Executed::Outcome(IndexBuildOutcome::Failed(BuildError::Other(e))))
    }

    fn try_certify(
        self: &std::sync::Arc<Self>,
        generation: GenerationId,
    ) -> Result<Executed, String> {
        let (token, labels) = match self.take_certification(generation)? {
            Ok(taken) => taken,
            Err(executed) => return Ok(executed),
        };
        // No wait for older transactions: the publishing commit drained or
        // refused every writer still on its way under the revision before
        // (`CandidatePublished`), and a later one is held to the candidate.
        // Every node the proof must see is in the store already.
        self.set_phase(generation, BuildPhase::Indexing { indexed: None });
        let mut refused = Refusals {
            labels: self.prove(generation, &labels)?,
            cause: None,
        };
        #[cfg(any(test, feature = "test-hooks"))]
        super::after_proof();
        #[cfg(any(test, feature = "test-hooks"))]
        if super::stops_after_proof() {
            return Ok(Executed::Lost);
        }
        if refused.labels.is_empty() {
            match self.reconcile(generation, &labels)? {
                Some(not_reconciled) => refused = not_reconciled,
                // The process is closing: the record stays running, and the
                // certification is taken again where the storage is opened.
                None => return Ok(Executed::Lost),
            }
        }
        let concluded = self.conclude_certification(generation, token, &labels, refused)?;
        // The outcome is recorded and the seat free without the fold of what
        // the change left apart; a closing process leaves it to the next open.
        if let Err(why) = self.request_fold() {
            tracing::info!(%why, "the parts of a concluded change are left to the next open");
        }
        #[cfg(any(test, feature = "test-hooks"))]
        super::after_certification();
        Ok(concluded)
    }

    /// Place the label lookup postings of the stored nodes whose labels a
    /// candidate changing what a type implies moves, into the parts
    /// published with it. Returns every label refused, with why, when the
    /// placement could not be completed (the candidates of such a change
    /// are put in force together or not at all), none when it was, and
    /// `None` when the process is closing.
    fn reconcile(
        &self,
        generation: GenerationId,
        labels: &[String],
    ) -> Result<Option<Refusals>, String> {
        let env = self.env.as_ref();
        let store = LocalSchemaStore::new(env.engine());
        // The set's labels are read at one view of the catalog.
        let (view, pin) = store.pin_catalog_view();
        let mut moves = false;
        for label in labels {
            moves |= store
                .load_label_at(view, label, None)
                .map_err(text)?
                .is_some_and(|s| s.candidate_changes_implies());
        }
        drop(pin);
        if !moves {
            return Ok(Some(Refusals::default()));
        }
        let fields = env.fields()?;
        // Copied before the pass runs: a guard held through it would hold up
        // a retune of the configuration for as long as the pass takes.
        let config = *self.config.read();
        let placed = crate::index::reconcile::Reconcile {
            engine: env.engine(),
            oracle: env.oracle(),
            interner: &fields,
            shard_id: env.shard_id(),
            operation: generation,
            page: config.reconcile_page,
            page_bytes: config.maintenance_page_bytes,
            lag_wait: config.older_transactions_wait,
            stop: Some(&self.stopping),
        }
        .run(&mut |txn| env.commit_page(txn));
        match placed {
            // The candidates are put in force only once this member's search
            // indexes answer readers of them: activation is what makes those
            // readers, and an index not ready for them would answer by
            // reading every node instead.
            Ok(_) => Ok(match self.await_search_prepared(generation)? {
                SearchIndexes::Prepared => Some(Refusals::default()),
                SearchIndexes::Refused(why) => Some(Refusals::by_index(labels, &why)),
                SearchIndexes::Closing => None,
            }),
            Err(crate::index::build::BackfillError::Stopped) => Ok(None),
            Err(e) => Ok(Some(Refusals {
                cause: e.cause(),
                labels: labels
                    .iter()
                    .map(|label| {
                        (
                            label.clone(),
                            format!("the carriers of :{label} were not reconciled: {e}"),
                        )
                    })
                    .collect(),
            })),
        }
    }

    /// Wait until every text and vector index of this member answers
    /// readers of both the facts in force and the published candidates
    /// (see [`crate::index::selection::prepared`]): the workers maintaining
    /// them prepare each from the catalog, and every change of what one
    /// holds wakes this wait. A worker that could not read the store when it
    /// was told of the change is asked to look again from here, while this
    /// waits for it. Only the indexes of labels `generation` moves are waited
    /// for: another change's are its own to wait for, or to be refused by.
    ///
    /// A vector index that cannot take a node the change would bring it ends
    /// the wait: no other look of its worker prepares it. The vector indexes
    /// are therefore waited for before the text ones, which refuse nothing.
    /// One declared without a dimension is waited for until it is known what
    /// the change gives it ([`gained`]).
    fn await_search_prepared(&self, generation: GenerationId) -> Result<SearchIndexes, String> {
        use crate::index::membership::label_lookup_at;
        use crate::index::selection::HeldChanges;
        use crate::index::vector_registry::Following;
        let env = self.env.as_ref();
        let engine = env.engine();
        let waits: [Option<&HeldChanges>; 2] = [
            env.vector_registry().map(|r| r.held_changes().as_ref()),
            env.text_registry().map(|r| r.held_changes()),
        ];
        loop {
            if self.stopping.load(core::sync::atomic::Ordering::Acquire) {
                return Ok(SearchIndexes::Closing);
            }
            // Read before what the indexes hold is: a change after the read
            // ends the wait below.
            let seen = waits.map(|w| w.map(HeldChanges::seen));
            // The carriers are read from the catalog alone: the types and
            // the implications, no node.
            let (snapshot, pin) = LocalSchemaStore::new(engine).pin_catalog_view();
            let lookup = label_lookup_at(engine, snapshot).map_err(text)?;
            let mut moved = |label: &str| {
                gained::moved_carriers(engine, snapshot, lookup.as_ref(), generation, label)
            };
            let mut vectors = match env.vector_registry() {
                Some(r) => match r.following(generation, &mut moved).map_err(text)? {
                    Following::Refused(refused) => {
                        return Ok(SearchIndexes::Refused(refused.to_string()));
                    }
                    Following::Unprepared(indexes) => indexes,
                    Following::Prepared => Vec::new(),
                },
                None => Vec::new(),
            };
            if vectors.is_empty() {
                let gained = gained::gained_dimensions(engine, env.vector_registry(), generation);
                match gained.map_err(text)? {
                    GainedDimensions::Known(_) => {}
                    GainedDimensions::Unknown(indexes) => vectors = indexes,
                    GainedDimensions::Refused(why) => return Ok(SearchIndexes::Refused(why)),
                }
            }
            let texts = match env.text_registry() {
                Some(r) => r.unprepared(&mut moved).map_err(text)?,
                None => Vec::new(),
            };
            let unprepared = [vectors, texts];
            // The view is not held through the wait below.
            drop(pin);
            let Some(at) = unprepared.iter().position(|u| !u.is_empty()) else {
                #[cfg(any(test, feature = "test-hooks"))]
                super::after_prepared();
                return Ok(SearchIndexes::Prepared);
            };
            tracing::debug!(
                indexes = ?unprepared[at],
                "the change waits for search indexes to follow it"
            );
            if let (Some(changes), Some(seen)) = (waits[at], seen[at]) {
                let due = changes.ask_again().unwrap_or(SEARCH_RECHECK);
                let recheck = std::time::Instant::now().checked_add(due.min(SEARCH_RECHECK));
                changes.wait_past(seen, None, recheck, None);
            }
        }
    }

    /// Check the stored nodes of `labels` against their candidates as
    /// published with `generation`, in one pass. Returns the labels refused,
    /// each with why; a candidate no longer there (withdrawn, or the label
    /// dropped) refuses itself.
    fn prove(
        &self,
        generation: GenerationId,
        labels: &[String],
    ) -> Result<Vec<(String, String)>, String> {
        let engine = self.env.engine();
        let store = LocalSchemaStore::new(engine);
        let mut refused = Vec::new();
        let mut candidates = Vec::with_capacity(labels.len());
        let mut published = Vec::with_capacity(labels.len());
        // The candidates of the set are read at one view of the catalog.
        let (view, pin) = store.pin_catalog_view();
        for label in labels {
            let schema = store
                .load_label_at(view, label, None)
                .map_err(text)?
                .filter(|s| s.candidate().is_some_and(|c| c.operation == generation));
            match schema.as_ref().and_then(|s| s.candidate_schema()) {
                Some(candidate) => {
                    candidates.push(candidate);
                    published.extend(schema);
                }
                None => refused.push((
                    label.clone(),
                    format!("the candidate definition of :{label} is no longer published"),
                )),
            }
        }
        drop(pin);
        // The carriers of a type whose candidate changes what it implies
        // answer to the explicit constraints of the labels they come to carry.
        match coordinode_storage::engine::claims::evaluate::implication_violations(
            engine, &published,
        ) {
            Ok(violations) => refused.extend(violations.into_iter().map(|(label, v)| {
                let why = format!(
                    "the definition of :{label} is not put in force: node {} breaks it ({})",
                    v.node.to_element_id(),
                    v.reason
                );
                (label, why)
            })),
            Err(e) => refused.extend(
                published
                    .iter()
                    .map(|s| (s.name.clone(), format!("certify :{}: {e}", s.name))),
            ),
        }
        match coordinode_storage::engine::claims::evaluate::label_schema_violations(
            engine,
            &candidates,
        ) {
            Ok(violations) => refused.extend(violations.into_iter().map(|(label, v)| {
                let why = format!(
                    "the definition of :{label} is not put in force: node {} breaks it ({})",
                    v.node.to_element_id(),
                    v.reason
                );
                (label, why)
            })),
            Err(e) => refused.extend(
                candidates
                    .iter()
                    .map(|c| (c.name.clone(), format!("certify :{}: {e}", c.name))),
            ),
        }
        Ok(refused)
    }

    /// Take the certification `generation`: its record moves to running
    /// under a fresh token, conditioned on the record as read. `Err` with
    /// how the attempt ended when there is nothing to take.
    fn take_certification(
        &self,
        generation: GenerationId,
    ) -> Result<Result<(u64, Vec<String>), Executed>, String> {
        let env = self.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        for () in move_attempts() {
            let Some((mut record, version)) = store.load_certification(generation).map_err(text)?
            else {
                return Ok(Err(Executed::Outcome(IndexBuildOutcome::Cancelled)));
            };
            if let Some(outcome) = terminal_outcome(&record.state) {
                return Ok(Err(Executed::Outcome(outcome)));
            }
            let token = next_token();
            record.state = BuildState::Running { executor: token };
            let committed = {
                let mut txn = begin_catalog_move(env);
                store
                    .put_certification_txn(&mut txn, &record, Some(version))
                    .map_err(text)?;
                env.commit_catalog(&mut txn)
            };
            match committed {
                Ok(()) => return Ok(Ok((token, record.labels))),
                Err(e) if is_contention(&e) => continue,
                Err(e) if cannot_move_here(&e) => return Ok(Err(Executed::Lost)),
                Err(e) => return Err(e.to_string()),
            }
        }
        Err(format!(
            "the certification {} kept moving while it was being taken",
            generation.as_raw()
        ))
    }

    /// The last move of the certification the executor holding `token`
    /// took: every candidate of `labels` not `refused` put in force, the
    /// refused ones withdrawn, and the record ended, in one commit
    /// conditioned on the record still naming the token and on each label's
    /// schema as read; retried while a conflicting move leaves the
    /// certification the executor's. A set with a candidate changing what a
    /// type implies is coupled: one refusal withdraws them all, and the
    /// label lookup's parts of the change conclude in the same commit.
    ///
    /// The vector indexes the change gives a dimension take it in the same
    /// commit. An index that came since they were waited for is waited for
    /// too, before the change is put in force.
    fn conclude_certification(
        &self,
        generation: GenerationId,
        token: u64,
        labels: &[String],
        mut refusals: Refusals,
    ) -> Result<Executed, String> {
        let coupled = is_coupled(self.env.engine(), labels, generation).map_err(text)?;
        loop {
            let concluded = self.try_conclude(generation, token, labels, coupled, &mut refusals)?;
            if let Some(executed) = concluded {
                return Ok(executed);
            }
            match self.await_search_prepared(generation)? {
                SearchIndexes::Prepared => {}
                SearchIndexes::Refused(why) => refusals = Refusals::by_index(labels, &why),
                SearchIndexes::Closing => return Ok(Executed::Lost),
            }
        }
    }

    /// The attempts at the commit of [`Self::conclude_certification`]; `None`
    /// when it is not known yet what the change gives some index.
    fn try_conclude(
        &self,
        generation: GenerationId,
        token: u64,
        labels: &[String],
        coupled: bool,
        refusals: &mut Refusals,
    ) -> Result<Option<Executed>, String> {
        let env = self.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        let page_bytes = self.config.read().maintenance_page_bytes;
        // Kept through every attempt: a fold let in between two of them would
        // refuse the next.
        let _held = self.hold_folds();
        for () in move_attempts() {
            let Some((mut record, version)) = store.load_certification(generation).map_err(text)?
            else {
                return Ok(Some(Executed::Outcome(IndexBuildOutcome::Cancelled)));
            };
            if let Some(ended) = no_longer_held(&record.state, token) {
                return Ok(Some(ended));
            }
            // Read after the record: an index whose stored vectors were
            // surveyed since then moved it (`Shared::publish_surveyed`).
            let taken = if coupled {
                self.decide_coupled(generation, labels, refusals)?
            } else {
                Some(Vec::new())
            };
            let Some(mut taken) = taken else {
                return Ok(None);
            };
            let committed = {
                let mut txn = begin_catalog_move(env);
                let staged = stage_set(
                    env.engine(),
                    &mut txn,
                    labels,
                    generation,
                    coupled.then_some(taken.as_slice()),
                    &mut refusals.labels,
                )?;
                let Some(withdrawn) = staged else {
                    continue;
                };
                let concluded = if withdrawn.is_empty() {
                    PartState::InForce
                } else {
                    taken.clear();
                    PartState::Withdrawn
                };
                stage_selection_conclusion(
                    env.engine(),
                    &mut txn,
                    generation,
                    concluded,
                    page_bytes,
                )
                .map_err(text)?;
                let (state, outcome) = ending(&withdrawn, refusals.cause);
                record.state = state;
                record.refused = withdrawn;
                store
                    .put_certification_txn(&mut txn, &record, Some(version))
                    .map_err(text)?;
                env.commit_catalog(&mut txn).map(|()| outcome)
            };
            match committed {
                Ok(outcome) => {
                    self.take_gained(&taken);
                    refresh_lookup(env, generation, page_bytes).map_err(text)?;
                    return Ok(Some(Executed::Outcome(outcome)));
                }
                Err(e) if is_contention(&e) => continue,
                Err(e) if cannot_move_here(&e) => return Ok(Some(Executed::Lost)),
                Err(e) => return Err(e.to_string()),
            }
        }
        Err(format!(
            "the certification {} kept moving while it was being concluded",
            generation.as_raw()
        ))
    }

    /// What the coupled change `generation` of `labels` gives each index, as
    /// it stands now; none when the change is refused, by `refusals` already
    /// or by an index that cannot hold what it brings, every label then named
    /// in them. `None` when it is not known yet: nothing is to be put in
    /// force or withdrawn.
    fn decide_coupled(
        &self,
        generation: GenerationId,
        labels: &[String],
        refusals: &mut Refusals,
    ) -> Result<Option<Vec<GainedDimension>>, String> {
        if refusals.labels.is_empty() {
            let env = self.env.as_ref();
            let gained = gained::gained_dimensions(env.engine(), env.vector_registry(), generation);
            match gained.map_err(text)? {
                GainedDimensions::Known(indexes) => return Ok(Some(indexes)),
                GainedDimensions::Unknown(_) => return Ok(None),
                GainedDimensions::Refused(why) => *refusals = Refusals::by_index(labels, &why),
            }
        }
        withdraw_all(labels, &mut refusals.labels);
        Ok(Some(Vec::new()))
    }

    /// Have this member's indexes take the dimensions the committed change
    /// gave them.
    fn take_gained(&self, gained: &[GainedDimension]) {
        let Some(registry) = self.env.vector_registry() else {
            return;
        };
        for (index, dimension) in gained.iter().filter_map(GainedDimension::taken) {
            registry.take_dimension(index, dimension);
        }
    }
}

/// How a certification whose record is at `state` ended for the executor
/// holding `token`; `None` while it is that executor's.
fn no_longer_held(state: &BuildState, token: u64) -> Option<Executed> {
    if *state == (BuildState::Running { executor: token }) {
        return None;
    }
    Some(match terminal_outcome(state) {
        Some(outcome) => Executed::Outcome(outcome),
        None => Executed::Lost,
    })
}

/// Stage the outcome of the set `labels` of the certification `generation`:
/// the candidates [put in force or withdrawn](stage_candidates), and what that
/// gives the indexes. `coupled` is what a coupled set gives them, and `None`
/// for one whose candidates stand each for itself. Returns the labels not put
/// in force.
///
/// `None` when it is to be staged again in a fresh transaction: against a
/// commit still being applied, or because a coupled candidate vanished after
/// others were staged in force, of which none may be then. `refused` names
/// them all for the next time.
fn stage_set(
    engine: &coordinode_storage::engine::core::StorageEngine,
    txn: &mut coordinode_storage::engine::transaction::Transaction<'_>,
    labels: &[String],
    generation: GenerationId,
    coupled: Option<&[GainedDimension]>,
    refused: &mut Vec<(String, String)>,
) -> Result<Option<Vec<(String, String)>>, String> {
    let withdrawn = match stage_candidates(engine, txn, labels, generation, refused) {
        Err(e) if is_being_applied(&e) => return Ok(None),
        staged => staged.map_err(text)?,
    };
    if coupled.is_some() && withdrawn.len() > refused.len() {
        *refused = withdrawn;
        return Ok(None);
    }
    let gained = if withdrawn.is_empty() {
        if coupled.is_some() {
            stage_scope_changes(engine, txn, labels, generation).map_err(text)?;
        }
        gained::stage_gained(engine, txn, generation, coupled.unwrap_or_default())
    } else {
        gained::stage_none_gained(engine, txn, generation)
    };
    match gained {
        Err(e) if is_being_applied(&e) => Ok(None),
        staged => staged.map(|()| Some(withdrawn)).map_err(text),
    }
}

/// Whether the certification `generation` couples the whole set `labels`: it
/// holds a candidate changing what a type implies, or two of its candidates
/// are of a type and a label it implies and neither fits the other's
/// definition as it is now, so one may not come into force without the other.
fn is_coupled(
    engine: &coordinode_storage::engine::core::StorageEngine,
    labels: &[String],
    generation: GenerationId,
) -> Result<bool, StoreError> {
    let schemas = LocalSchemaStore::new(engine);
    // The set's labels are read at one view of the catalog.
    let (view, _pin) = schemas.pin_catalog_view();
    let mut published = std::collections::BTreeMap::new();
    for label in labels {
        let Some(schema) = schemas
            .load_label_at(view, label, None)?
            .filter(|s| s.candidate().is_some_and(|c| c.operation == generation))
        else {
            continue;
        };
        if schema.candidate_changes_implies() {
            return Ok(true);
        }
        published.insert(label.as_str(), schema);
    }
    Ok(published.values().any(|child| {
        child
            .implies()
            .iter()
            .filter_map(|parent| published.get(parent.as_str()))
            .any(|parent| coordinode_core::schema::labels::candidates_come_together(child, parent))
    }))
}

/// Add to `refused` every label of the coupled set `labels` it does not name
/// yet.
fn withdraw_all(labels: &[String], refused: &mut Vec<(String, String)>) {
    for label in labels {
        if !refused.iter().any(|(l, _)| l == label) {
            refused.push((
                label.clone(),
                format!(
                    "the definition of :{label} is withdrawn with the change it was \
                     published with"
                ),
            ));
        }
    }
}

/// Stage every candidate `generation` of `labels` put in force, the
/// `refused` ones withdrawn. Returns the labels not put in force, each with
/// why: the refused ones, and those whose candidate was withdrawn or
/// replaced meanwhile, of which nothing is left to put in force.
fn stage_candidates(
    engine: &coordinode_storage::engine::core::StorageEngine,
    txn: &mut coordinode_storage::engine::transaction::Transaction<'_>,
    labels: &[String],
    generation: GenerationId,
    refused: &[(String, String)],
) -> Result<Vec<(String, String)>, StoreError> {
    let mut withdrawn = refused.to_vec();
    for label in labels {
        if withdrawn.iter().any(|(l, _)| l == label) {
            stage_withdrawal(engine, txn, label, generation)?;
        } else if !stage_activation(engine, txn, label, generation)? {
            withdrawn.push((
                label.clone(),
                format!("the candidate definition of :{label} is no longer published"),
            ));
        }
    }
    Ok(withdrawn)
}

/// How a certification that put in force every candidate but the
/// `withdrawn` ones ends: the state its record takes, and the outcome its
/// waiters learn.
fn ending(
    withdrawn: &[(String, String)],
    cause: Option<coordinode_modality::FailureCause>,
) -> (BuildState, IndexBuildOutcome) {
    if withdrawn.is_empty() {
        return (
            BuildState::Published,
            IndexBuildOutcome::Published { indexed: None },
        );
    }
    let reason = withdrawn
        .iter()
        .map(|(_, why)| why.as_str())
        .collect::<Vec<_>>()
        .join("; ");
    (
        BuildState::Failed {
            reason: reason.clone(),
            cause,
        },
        IndexBuildOutcome::Failed(BuildError::of(cause, reason)),
    )
}

/// Register the indexes with parts of the certification `generation` with
/// this member's writers as their records now stand, after a commit that
/// concluded them.
fn refresh_lookup(
    env: &dyn super::BuildEnvironment,
    generation: GenerationId,
    page_bytes: u64,
) -> Result<(), StoreError> {
    let budget = coordinode_core::budget::QueryBudget::new(page_bytes);
    crate::index::reconcile::register_parts_of(env.engine(), env.registry(), generation, &budget)
}

/// Stage the parts of the certification `generation` moving to `state` in
/// every index that keeps some, the label lookup and the declared indexes
/// alike, each conditioned on its record as read: readers pick their scopes
/// from that record, and a writer still bound to the record as it was is
/// refused at its commit.
fn stage_selection_conclusion(
    engine: &coordinode_storage::engine::core::StorageEngine,
    txn: &mut coordinode_storage::engine::transaction::Transaction<'_>,
    generation: GenerationId,
    state: PartState,
    page_bytes: u64,
) -> Result<(), StoreError> {
    let store = LocalIndexStore::new(engine);
    // Only the definitions keeping parts of this certification are read,
    // the rest of the catalog passed over by its parts within the page's
    // bytes.
    let budget = coordinode_core::budget::QueryBudget::new(page_bytes);
    let listed_all = store.definitions_with_part(|p| p.operation == generation, &budget)?;
    #[cfg(test)]
    after_listing();
    for listed in listed_all {
        // The record and its version in one read: the conclusion rewrites
        // exactly the definition its commit is conditioned on, never one
        // listed before a fold of another change moved it.
        let Some((mut def, version)) = store.definition_versioned(listed.id)? else {
            continue;
        };
        if !def.conclude_parts(generation, state) {
            continue;
        }
        store.expect_definition_txn(txn, def.id, Some(version))?;
        store.put_definition_txn(txn, &def)?;
    }
    Ok(())
}

/// Stage putting the candidate `generation` of `label` in force, at the
/// next revision, conditioned on the schema as read. `false` when the
/// label's schema carries no such candidate any more.
fn stage_activation(
    engine: &coordinode_storage::engine::core::StorageEngine,
    txn: &mut coordinode_storage::engine::transaction::Transaction<'_>,
    label: &str,
    generation: GenerationId,
) -> Result<bool, StoreError> {
    let store = LocalSchemaStore::new(engine);
    let budget = coordinode_modality::index::WriteBudget::of(txn);
    let mut paid = budget.get().empty_charge();
    let Some(mut schema) = store.load_label_for_update_txn(txn, label, Some(&mut paid))? else {
        return Ok(false);
    };
    if !schema
        .candidate()
        .is_some_and(|c| c.operation == generation)
    {
        return Ok(false);
    }
    schema.activate_candidate();
    // The presence and type constraints published with it were proved by
    // the same pass; a node key's index build activates it, not this.
    for name in validating_checks(&schema) {
        if let Some(constraint) = schema.constraint_mut(&name) {
            constraint.state = coordinode_core::schema::definition::ConstraintState::Active;
        }
    }
    schema.schema_revision = next_revision(&schema)?;
    // Every write since the candidate's publication was held to it, and
    // every stored node was proved against it: no scan at this commit.
    store.save_label_admitting_txn(txn, &schema)?;
    Ok(true)
}

/// Record, for the change feed, what the activation of the candidates of
/// `labels` changes in the labels each type implies: one scope change for
/// every type whose implied labels differ, the descendants of a changed type
/// included, with what it implied before and after. No node is enumerated:
/// a reader routes the change by the labels it names.
fn stage_scope_changes(
    engine: &coordinode_storage::engine::core::StorageEngine,
    txn: &mut coordinode_storage::engine::transaction::Transaction<'_>,
    labels: &[String],
    generation: GenerationId,
) -> Result<(), StoreError> {
    use crate::index::membership::CatalogMembership;
    use coordinode_core::budget::QueryBudget;
    use coordinode_core::txn::invariant::{Claim, ClaimPredicate};
    let Some(snapshot) = txn.snapshot() else {
        return Err(StoreError::Invariant(
            "an activation reads the catalog at no snapshot".to_string(),
        ));
    };
    let schemas = LocalSchemaStore::new(engine);
    let mut before = CatalogMembership::at(engine, snapshot);
    // Only these move what a type implies: a label activated with them whose
    // properties alone change brings neither its descendants in nor a
    // dependence of this commit on them.
    let mut activated = Vec::new();
    for label in labels {
        let read = schemas.load_label_at(snapshot, label, None)?;
        let changes = read.is_some_and(|s| {
            s.candidate().is_some_and(|c| c.operation == generation)
                && s.candidate_changes_implies()
        });
        if changes && let Some(id) = before.label_id(label)? {
            activated.push(id);
        }
    }
    if activated.is_empty() {
        return Ok(());
    }
    // A type implying an altered one, at any depth, changes with it: every
    // type that reaches one through what is in force or a candidate, each
    // judged once however many ways it does.
    let affected = schemas.implying_types_at(snapshot, &activated)?;
    let mut after = CatalogMembership::at(engine, snapshot).with_candidates_of(activated);
    // The labels whose definitions the comparison rests on.
    let mut read: std::collections::BTreeSet<_> = affected.iter().copied().collect();
    for id in affected {
        // A type that comes to imply one of them, or stops to, past the view
        // would be missing from the changes, or be in them with implications
        // it does not have.
        let claim = Claim::new(
            txn.implying_types_scope(id),
            ClaimPredicate::ImplyingTypesComplete,
            txn.schema_generation(),
        );
        txn.claim(claim);
        let was = before.implied_by(id)?;
        let is = after.implied_by(id)?;
        read.extend(was.iter().chain(&is));
        if was != is {
            txn.note_scope_change(coordinode_core::txn::proposal::ScopeChange {
                label: id,
                activation: generation.as_raw(),
                before: was,
                after: is,
            });
        }
    }
    for id in read {
        // Read again through the transaction, which holds the commit to the
        // definition the comparison used.
        let budget = txn.write_budget();
        let mut paid = budget.as_deref().map(QueryBudget::empty_charge);
        schemas.load_label_txn(txn, &before.name_of(id)?, paid.as_mut())?;
    }
    Ok(())
}

/// Stage the withdrawal of the candidate `generation` of `label`, at the
/// next revision, leaving the facts in force as they are. Nothing when the
/// schema carries no such candidate any more.
fn stage_withdrawal(
    engine: &coordinode_storage::engine::core::StorageEngine,
    txn: &mut coordinode_storage::engine::transaction::Transaction<'_>,
    label: &str,
    generation: GenerationId,
) -> Result<(), StoreError> {
    let store = LocalSchemaStore::new(engine);
    let budget = coordinode_modality::index::WriteBudget::of(txn);
    let mut paid = budget.get().empty_charge();
    let Some(mut schema) = store.load_label_for_update_txn(txn, label, Some(&mut paid))? else {
        return Ok(());
    };
    if !schema
        .candidate()
        .is_some_and(|c| c.operation == generation)
    {
        return Ok(());
    }
    schema.take_candidate();
    // The presence and type constraints the proof was to put in force go
    // with it, their names released.
    for name in validating_checks(&schema) {
        schema.remove_constraint(&name);
        store.release_constraint_name_txn(txn, &name)?;
    }
    schema.schema_revision = next_revision(&schema)?;
    store.save_label_admitting_txn(txn, &schema)
}

/// The presence and type constraints of `schema` still validating: the
/// ones a certification proves, as opposed to those an index build does.
fn validating_checks(schema: &coordinode_core::schema::definition::LabelSchema) -> Vec<String> {
    schema
        .constraints()
        .iter()
        .filter(|c| {
            c.state == coordinode_core::schema::definition::ConstraintState::Validating
                && c.checks_each_node()
                && !c.owns_index()
        })
        .map(|c| c.name.clone())
        .collect()
}

/// The revision a change of `schema` is published at.
fn next_revision(
    schema: &coordinode_core::schema::definition::LabelSchema,
) -> Result<u64, StoreError> {
    schema.schema_revision.checked_add(1).ok_or_else(|| {
        StoreError::Invariant(format!(
            "label '{}' has no schema revision left",
            schema.name
        ))
    })
}

/// A step a test runs once a conclusion has listed the definitions and
/// before it reads any of them: the window a fold of another change races
/// it in.
#[cfg(test)]
type ListedHook = Box<dyn FnOnce() + Send>;

#[cfg(test)]
static AFTER_LISTING: parking_lot::Mutex<Option<ListedHook>> = parking_lot::Mutex::new(None);

#[cfg(test)]
fn after_listing() {
    let hook = AFTER_LISTING.lock().take();
    if let Some(hook) = hook {
        hook();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
