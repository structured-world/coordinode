//! A node's label membership as the index layer judges it: the labels its
//! record stores and the ones its type implies, compiled once per type from
//! the catalog the pass reads, so a pass over many nodes reads no catalog
//! and walks no implication per node.

use coordinode_core::budget::BatchedWork;
use coordinode_core::graph::node::NodeRecord;
use coordinode_core::schema::label_id::LabelId;
use coordinode_core::schema::labels::{ImpliedCache, LabelFacts, Membership};
use coordinode_modality::{
    IndexDefinition, IndexStore as _, LocalIndexStore, LocalSchemaStore, SchemaStore as _,
    StoreError,
};
use coordinode_storage::engine::StorageSnapshot;
use coordinode_storage::engine::core::StorageEngine;

/// The nodes that carry one label: those storing it, and those whose type is
/// one of the declared types implying it. Resolved once per index or pass,
/// never per node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelCarriers {
    /// The label's identity.
    pub label: LabelId,
    /// The declared types implying it.
    pub implying: Vec<LabelId>,
}

impl LabelCarriers {
    /// Carriers of `label` that no type implies.
    pub fn stored_only(label: LabelId) -> Self {
        Self {
            label,
            implying: Vec::new(),
        }
    }

    /// Whether a node storing `stored` carries the label.
    pub fn carried_by(&self, stored: &[LabelId]) -> bool {
        stored.contains(&self.label)
            || stored
                .first()
                .is_some_and(|primary| self.implying.contains(primary))
    }
}

/// The carriers of `label` in the latest catalog; `None` when the label has
/// no identity, and no node carries it.
///
/// # Errors
///
/// A catalog read failure, or an implication cycle the catalog holds.
pub fn label_carriers(
    engine: &StorageEngine,
    label: &str,
) -> Result<Option<LabelCarriers>, StoreError> {
    label_carriers_in(engine, label, &mut CatalogMembership::current(engine))
}

/// The carriers of `label` under the view of the catalog `cache` reads: a
/// snapshot's, or the one with every published candidate put in force.
///
/// # Errors
///
/// As [`label_carriers`].
pub fn label_carriers_in(
    engine: &StorageEngine,
    label: &str,
    cache: &mut CatalogMembership<'_>,
) -> Result<Option<LabelCarriers>, StoreError> {
    let Some(label) = cache.label_id(label)? else {
        return Ok(None);
    };
    label_carriers_of(engine, label, cache).map(Some)
}

/// The carriers of the label with identity `label` under the view of the
/// catalog `cache` reads, whatever name is bound to it there: a reader
/// bound to an identity keeps following it after its name is reused.
///
/// # Errors
///
/// As [`label_carriers`].
pub fn label_carriers_of(
    engine: &StorageEngine,
    label: LabelId,
    cache: &mut CatalogMembership<'_>,
) -> Result<LabelCarriers, StoreError> {
    let store = LocalSchemaStore::new(engine);
    // Every identity ever allocated, each judged by the view's own facts:
    // the latest catalog's types and implications are not the view's, which
    // may hold a type that implies nothing now, or a candidate's implication
    // the types in force lack. Identity records are never removed, so none
    // the view knows is missed; one allocated after it has no facts there.
    let mut implying = Vec::new();
    for (id, _) in store.label_names()? {
        if id != label && cache.of_stored(&[id])?.contains(label) {
            implying.push(id);
        }
    }
    // In id order: two views holding the same interpretation compare equal.
    implying.sort_unstable();
    Ok(LabelCarriers { label, implying })
}

/// [`label_carriers_in`] for the catalog's own work (a definition being put
/// in force, an index following it): the types implying `label` are found
/// through the reverse implications as `snapshot` reads them, never through
/// every identity the catalog ever allocated. `cache` judges each under its
/// interpretation and reads the same snapshot.
///
/// A label `snapshot` holds no binding of has no carriers, though it is bound
/// by now: the interpretations of one snapshot, read one after the other,
/// differ only by a change published in it.
///
/// # Errors
///
/// As [`label_carriers`].
pub fn implied_carriers_at(
    engine: &StorageEngine,
    snapshot: StorageSnapshot,
    label: &str,
    cache: &mut CatalogMembership<'_>,
) -> Result<Option<LabelCarriers>, StoreError> {
    let Some(label) = LocalSchemaStore::new(engine).label_id_bound_at(snapshot, label)? else {
        return Ok(None);
    };
    implied_carriers_of(engine, snapshot, label, cache).map(Some)
}

/// [`implied_carriers_at`] of the label with identity `label`, for a caller
/// that has resolved its name in `snapshot` already.
///
/// # Errors
///
/// As [`label_carriers`].
pub(crate) fn implied_carriers_of(
    engine: &StorageEngine,
    snapshot: StorageSnapshot,
    label: LabelId,
    cache: &mut CatalogMembership<'_>,
) -> Result<LabelCarriers, StoreError> {
    let mut implying = Vec::new();
    for id in LocalSchemaStore::new(engine).implying_types_at(snapshot, &[label])? {
        // One reached only through a candidate the view does not put in
        // force, or through one that drops the implication, does not count.
        if id != label && cache.of_stored(&[id])?.contains(label) {
            implying.push(id);
        }
    }
    Ok(LabelCarriers { label, implying })
}

/// The label lookup's definition as `snapshot` has it. It keeps parts for
/// every label a certification moves, whichever type's implication does it,
/// and one certification at a time moves a label: which one, its
/// [`IndexDefinition::proposed_operation`] tells.
///
/// # Errors
///
/// A storage or decode failure; the snapshot is no longer retained.
pub fn label_lookup_at(
    engine: &StorageEngine,
    snapshot: StorageSnapshot,
) -> Result<Option<IndexDefinition>, StoreError> {
    let store = LocalIndexStore::new(engine);
    // Published once under one id, which the latest state tells.
    let Some(latest) = store.label_lookup()? else {
        return Ok(None);
    };
    Ok(store
        .definition_versioned_at(snapshot, latest.id)?
        .map(|(lookup, _)| lookup))
}

/// [`implied_carriers_at`] in the latest catalog, held readable for the read.
///
/// # Errors
///
/// As [`label_carriers`].
pub fn carriers_in_force(
    engine: &StorageEngine,
    label: &str,
) -> Result<Option<LabelCarriers>, StoreError> {
    let (snapshot, _pin) = engine.pin_latest_snapshot();
    implied_carriers_at(
        engine,
        snapshot,
        label,
        &mut CatalogMembership::at(engine, snapshot),
    )
}

/// Which state of the catalog a membership judges by.
#[derive(Debug, Clone, Copy)]
enum CatalogView {
    /// The catalog as an operational snapshot reads it.
    Snapshot(StorageSnapshot),
    /// The catalog as it stood at a system time, read from its retained
    /// binding history.
    KnownAt(coordinode_core::txn::timestamp::Timestamp),
}

/// The membership of the records one pass reads, under one view of the
/// catalog, pinned for the whole pass: every fact it judges by is of one
/// committed state, never a mix of several.
pub struct CatalogMembership<'a> {
    engine: &'a StorageEngine,
    view: CatalogView,
    /// Keeps the catalog of `snapshot` readable for the whole pass: no
    /// compaction collects a version it still judges by. `None` when the
    /// snapshot was already below the collection watermark, which the reads
    /// then report.
    _pin: Option<coordinode_storage::engine::coordinator::SnapshotPin>,
    implied: ImpliedCache,
    ids: rustc_hash::FxHashMap<String, Option<LabelId>>,
    /// Whether a label's published candidate answers for it instead of the
    /// facts in force.
    candidates: bool,
    /// Labels whose published candidate answers for them while every other
    /// label's facts in force do: the interpretation one activation puts in
    /// force, without a candidate of another one.
    candidates_of: Vec<LabelId>,
    /// Where what the pass learns of the catalog is charged before it is
    /// kept, when it holds to a memory budget.
    budget: Option<&'a coordinode_core::budget::QueryBudget>,
}

impl<'a> CatalogMembership<'a> {
    /// Membership under the catalog as it stands now.
    pub fn current(engine: &'a StorageEngine) -> Self {
        let (snapshot, pin) = engine.pin_latest_snapshot();
        Self::pinned(engine, snapshot, pin)
    }

    /// Membership under the catalog as it stands now with every published
    /// candidate put in force: what a node carries once the changes being
    /// proved are.
    pub fn candidates(engine: &'a StorageEngine) -> Self {
        let (snapshot, pin) = engine.pin_latest_snapshot();
        Self {
            candidates: true,
            ..Self::pinned(engine, snapshot, pin)
        }
    }

    /// Membership under the catalog as `snapshot` reads it.
    pub fn at(engine: &'a StorageEngine, snapshot: StorageSnapshot) -> Self {
        Self::pinned(engine, snapshot, engine.pin_snapshot_at(snapshot))
    }

    /// Membership under the catalog as it stood at system time `known_at`,
    /// read from the retained binding history: it holds however long ago
    /// `known_at` is, where an operational snapshot that old may be gone.
    /// The facts in force then; a candidate published but not yet in force
    /// was not the interpretation.
    pub fn known_at(
        engine: &'a StorageEngine,
        known_at: coordinode_core::txn::timestamp::Timestamp,
    ) -> Self {
        Self {
            engine,
            view: CatalogView::KnownAt(known_at),
            _pin: None,
            implied: ImpliedCache::default(),
            ids: rustc_hash::FxHashMap::default(),
            candidates: false,
            candidates_of: Vec::new(),
            budget: None,
        }
    }

    /// The same view with the published candidates of `labels` put in force,
    /// and only theirs.
    pub fn with_candidates_of(self, labels: Vec<LabelId>) -> Self {
        Self {
            candidates_of: labels,
            ..self
        }
    }

    fn pinned(
        engine: &'a StorageEngine,
        snapshot: StorageSnapshot,
        pin: Option<coordinode_storage::engine::coordinator::SnapshotPin>,
    ) -> Self {
        Self {
            engine,
            view: CatalogView::Snapshot(snapshot),
            _pin: pin,
            implied: ImpliedCache::default(),
            ids: rustc_hash::FxHashMap::default(),
            candidates: false,
            candidates_of: Vec::new(),
            budget: None,
        }
    }

    /// The same membership, charging `budget` for every catalog fact it
    /// keeps before keeping it, for as long as the budget lives: the names
    /// it binds, the implications it reads and the closures it compiles.
    /// A fact that does not fit fails the read with the budget's refusal.
    pub fn charged_to(self, budget: &'a coordinode_core::budget::QueryBudget) -> Self {
        Self {
            budget: Some(budget),
            ..self
        }
    }

    /// Charge `bytes` about to be kept to the budget, when there is one.
    fn charge(&self, bytes: usize) -> Result<(), StoreError> {
        if let Some(budget) = self.budget {
            // Bytes of memory about to exist: fits in u64.
            budget.reserve(bytes as u64)?.keep_until_query_ends();
        }
        Ok(())
    }

    /// [`Self::candidates`] as `snapshot` reads the catalog: with
    /// [`Self::at`] on the same snapshot, the facts in force and the
    /// candidates of one committed state.
    pub fn candidates_at(engine: &'a StorageEngine, snapshot: StorageSnapshot) -> Self {
        Self {
            candidates: true,
            ..Self::at(engine, snapshot)
        }
    }

    /// The identity label `name` is bound to under the view; `None` when it
    /// has none, which no node can carry.
    ///
    /// # Errors
    ///
    /// A catalog read failure.
    pub fn label_id(&mut self, name: &str) -> Result<Option<LabelId>, StoreError> {
        if let Some(id) = self.ids.get(name) {
            return Ok(*id);
        }
        let store = LocalSchemaStore::new(self.engine);
        let id = match self.view {
            CatalogView::Snapshot(snapshot) => store.label_id_at(snapshot, name)?,
            CatalogView::KnownAt(known_at) => store
                .binding_known_at(name, known_at)?
                .and_then(|binding| binding.live_id()),
        };
        // The name, and its entry three times over with its control byte:
        // a hash map holds a little over twice the room its entries take.
        self.charge(name.len() + 3 * (core::mem::size_of::<(String, Option<LabelId>)>() + 1))?;
        self.ids.insert(name.to_string(), id);
        Ok(id)
    }

    /// The name label `id` was allocated for.
    ///
    /// # Errors
    ///
    /// A catalog read failure, or an id without an identity record.
    pub fn name_of(&self, id: LabelId) -> Result<String, StoreError> {
        LocalSchemaStore::new(self.engine)
            .label_name(id)?
            .ok_or_else(|| StoreError::Decode {
                kind: "label identity",
                message: format!("label {id} has no identity record"),
            })
    }

    /// What the catalog says about label `id` under the view.
    fn facts(&mut self, id: LabelId) -> Result<LabelFacts, StoreError> {
        // The name and the implied names live while the facts are read:
        // charged before each is decoded and released after.
        let mut read = self.budget.map(|b| b.empty_charge());
        let mut charge = |bytes: usize| {
            if let Some(read) = read.as_mut() {
                // Bytes of memory about to exist: fits in u64.
                read.grow(bytes as u64)?;
            }
            Ok(())
        };
        let store = LocalSchemaStore::new(self.engine);
        let (name, facts) = match self.view {
            CatalogView::Snapshot(snapshot) => {
                let candidate = self.candidates || self.candidates_of.contains(&id);
                store.implication_facts_at(snapshot, id, candidate, &mut charge)?
            }
            CatalogView::KnownAt(known_at) => {
                store.implication_facts_known_at(known_at, id, &mut charge)?
            }
        };
        let Some(facts) = facts else {
            return Ok(LabelFacts::default());
        };
        // Kept for the rest of the pass, each `n` implications: the list
        // built here and its shared copy (2n); the walk's pending stack,
        // which takes each of them once and grows to at most twice what it
        // holds (2n); and the label's own slot in the closure, which also
        // grows to at most twice what it holds and is copied once into the
        // compiled slice (3). Every label the walk visits is read here once,
        // so this covers the whole walk.
        let n = facts.implies.len();
        self.charge(
            (4 * n + 3) * core::mem::size_of::<LabelId>() + 2 * core::mem::size_of::<usize>(),
        )?;
        let mut implies = Vec::with_capacity(n);
        let mut bound = self.budget.map(BatchedWork::new);
        for implied in &facts.implies {
            if let Some(bound) = &mut bound {
                bound.add(1)?;
            }
            let Some(implied_id) = self.label_id(implied)? else {
                return Err(StoreError::Invariant(format!(
                    ":{name} implies :{implied}, which has no identity"
                )));
            };
            implies.push(implied_id);
        }
        if let Some(bound) = bound {
            bound.hand_over()?;
        }
        drop(read);
        Ok(LabelFacts {
            kind: facts.kind,
            implies: implies.into(),
        })
    }

    /// Every label `record` carries: its stored ones and the ones its type
    /// implies.
    ///
    /// # Errors
    ///
    /// A catalog read failure, or an implication cycle the catalog holds.
    pub fn of<'r>(&'r mut self, record: &'r NodeRecord) -> Result<Membership<'r>, StoreError> {
        self.of_stored(&record.labels)
    }

    /// [`Self::of`] for a node whose stored labels are `stored`.
    ///
    /// # Errors
    ///
    /// As [`Self::of`].
    pub fn of_stored<'r>(
        &'r mut self,
        stored: &'r [LabelId],
    ) -> Result<Membership<'r>, StoreError> {
        if let Some(&primary) = stored.first()
            && self.implied.implied(primary).is_none()
        {
            // The compiled type's entry three times over with its control
            // byte, as a hash map holds it; its labels are charged as the
            // walk reads them.
            self.charge(
                3 * (core::mem::size_of::<(
                    LabelId,
                    coordinode_core::schema::labels::ImpliedLabels,
                )>() + 1),
            )?;
            let mut walked = self.budget.map(BatchedWork::new);
            let mut implied = core::mem::take(&mut self.implied);
            let compiled = implied.compile(
                primary,
                |id| self.facts(id),
                |units| Ok(walked.as_mut().map_or(Ok(()), |walked| walked.add(units))?),
            );
            self.implied = implied;
            compiled?.map_err(|e| {
                StoreError::Invariant(format!("labels imply one another in a cycle: {e:?}"))
            })?;
            if let Some(walked) = walked {
                walked.hand_over()?;
            }
        }
        Ok(self
            .implied
            .membership(stored)
            .unwrap_or_else(|| Membership::stored_only(stored)))
    }

    /// What type label `label` implies under the view, transitively, without
    /// itself, in label order.
    ///
    /// # Errors
    ///
    /// As [`Self::of`].
    pub fn implied_by(&mut self, label: LabelId) -> Result<Vec<LabelId>, StoreError> {
        let stored = [label];
        let mut implied: Vec<LabelId> = self
            .of_stored(&stored)?
            .iter()
            .filter(|&l| l != label)
            .collect();
        implied.sort_unstable();
        implied.dedup();
        Ok(implied)
    }

    /// Whether `record` carries `label`.
    ///
    /// # Errors
    ///
    /// As [`Self::of`].
    pub fn carries(&mut self, record: &NodeRecord, label: LabelId) -> Result<bool, StoreError> {
        if record.stores_label(label) {
            return Ok(true);
        }
        Ok(self.of(record)?.contains(label))
    }

    /// [`Self::carries`] for the label named `label`; a label without an
    /// identity is carried by no node.
    ///
    /// # Errors
    ///
    /// As [`Self::of`].
    pub fn carries_named(&mut self, record: &NodeRecord, label: &str) -> Result<bool, StoreError> {
        match self.label_id(label)? {
            Some(id) => self.carries(record, id),
            None => Ok(false),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
