//! Index registry: the B-tree index definitions in force, and the
//! maintenance of their entries as nodes are created, changed and deleted.
//!
//! Every entry is staged in the writing statement's transaction (see
//! [`coordinode_modality::IndexStore`]), so it commits, replicates and rolls
//! back with the data it indexes.

use std::sync::Arc;

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use coordinode_core::budget::{BudgetStop, MemoryCharge};
use coordinode_core::graph::node::{NodeId, ValidSpan};
use coordinode_core::graph::types::Value;
use coordinode_core::index::derive::EntryOwner;
use coordinode_modality::{IndexStore as _, LocalCopy, LocalIndexStore, StoreError};
use coordinode_storage::engine::core::{RecordRoom, StorageEngine};
use coordinode_storage::engine::transaction::Transaction;
use coordinode_storage::error::StorageError;
use rustc_hash::{FxHashMap, FxHashSet};

use super::definition::{GenerationId, IndexDefinition, IndexId, IndexType, Integrity, Mismatch};
use crate::executor::row::push_charged;
use coordinode_modality::index_def::IntegrityState;

/// Registry of active indexes.
///
/// Interior mutability lets DDL executed inside a statement update the live
/// registry through the shared reference the execution context holds.
pub struct IndexRegistry {
    indexes: parking_lot::RwLock<Catalog>,
    /// Generations whose entries were found disagreeing with the records
    /// they name: none of them proves a value free or a result complete, so
    /// lookups answer from the records and every unique value taken in them
    /// is proved free against the whole label.
    integrity: parking_lot::Mutex<IntegrityView>,
    /// Whether any generation is suspect: the one check a healthy lookup
    /// pays.
    any_suspect: AtomicBool,
    /// Signalled when a disagreement is found, for the maintenance that
    /// records it.
    reported: parking_lot::Condvar,
    /// Orders the stored marks of this member's unfit copies: a mark written
    /// for a new report never lands before the removal of an older one.
    marks: parking_lot::Mutex<()>,
    /// Held while use guards are stored, so the generations waiting at the
    /// same time share one flush.
    arming: parking_lot::Mutex<()>,
    /// Flushes of this member's recovery state (use guards and marks) this
    /// registry has made.
    recovery_flushes: AtomicU64,
    /// Runs inside [`Self::verified_here`] right after the stored mark is
    /// removed, so a test can make a finding at that point.
    #[cfg(test)]
    after_mark_removed: parking_lot::Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
    /// Runs once, when the named part of the catalog is read and before what
    /// it holds is taken here, so a test can change it at that point.
    #[cfg(test)]
    after_catalog_read: parking_lot::Mutex<Option<CatalogReadHook>>,
}

/// What runs once the part of the catalog it names is read.
#[cfg(test)]
type CatalogReadHook = (CatalogPart, Box<dyn FnOnce() + Send>);

/// What a load reads of the catalog in one go.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CatalogPart {
    /// The integrity records.
    Integrity,
    /// This member's marks of its unfit copies.
    UnfitHere,
    /// The index definitions.
    Definitions,
}

/// The suspect generations as this process knows them, and the local copies
/// it uses.
#[derive(Default)]
struct IntegrityView {
    /// Suspect per the catalog's integrity records.
    recorded: FxHashSet<GenerationId>,
    /// How many times the catalog's integrity records were taken here: a
    /// reading begun before the latest of them may be older than it.
    loads: u64,
    /// Generations whose copy on this member was found disagreeing with the
    /// records: they answer from the records here until a check verifies
    /// this copy, whatever the catalog says about another member's.
    local: FxHashMap<GenerationId, LocalMark>,
    /// Source of [`LocalMark::revision`].
    last_revision: u64,
    /// Per generation, the revision of the last finding against this
    /// member's copy or of its last verification, never removed: two equal
    /// readings bracket a span in which the copy was neither found wrong nor
    /// proved again, which a lifted mark's absent revision cannot show.
    epochs: FxHashMap<GenerationId, u64>,
    /// Verified generations that were once damaged, with the earliest
    /// snapshot they answer for.
    trusted_from: FxHashMap<GenerationId, u64>,
    /// Disagreements found here, waiting to be recorded.
    reports: Vec<IntegrityReport>,
    /// The bytes the tuples of `reports` hold, as allocated.
    report_bytes: usize,
    /// A report was dropped at the bound: the maintenance finds the
    /// generations it would have named from the marks instead.
    overflowed: bool,
    /// Copies whose use guard is stored in this run.
    armed: FxHashSet<LocalCopy>,
    /// Generations whose copy reads resolve to now is among `armed`.
    armed_generations: FxHashSet<GenerationId>,
    /// Generations waiting for their guard, for the next flush to take.
    to_arm: FxHashSet<GenerationId>,
    /// Generations whose guard could not be stored: their copy is not used
    /// as evidence in this run, and the write is not tried again.
    unarmable: FxHashSet<GenerationId>,
    /// The guards are being closed: no copy is armed or used any more.
    closing: bool,
}

/// This member's own finding against one generation's copy.
#[derive(Debug, Clone, Copy)]
struct LocalMark {
    /// Moves with every disagreement found here, from one counter for all
    /// generations: a check proves the copy only if none arrived since the
    /// revision its pass started at.
    revision: u64,
    /// Where its stored copy stands.
    state: MarkState,
}

/// Whether a mark survives a restart on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MarkState {
    /// Found, its write not yet made: decided under the order lock right
    /// after the finding.
    Unwritten,
    /// Written and flushed.
    Stored,
    /// A write or flush of it failed: whether anything reached the disk is
    /// unknown, and a retry proves nothing (a failed fsync may have dropped
    /// the pages it reports clean afterwards). Never retried; the generation
    /// stays unfit in this process, and its use guard is never closed, so a
    /// restart verifies the copy before using it.
    Unknown,
}

/// A disagreement between an entry and a record, found by a read or a write
/// and waiting to be recorded in the catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegrityReport {
    /// The logical index.
    pub index: IndexId,
    /// The generation whose entry disagrees.
    pub generation: GenerationId,
    /// What was found.
    pub found: Mismatch,
}

/// This member's copy of one B-tree index generation or of the label
/// lookup, as diagnostics show it: the logical generation, the local
/// installation holding it, and how this member may use it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalCopyStatus {
    /// The generation the copy holds.
    pub generation: GenerationId,
    /// The index serving from the generation now; `None` once it left the
    /// catalog.
    pub index: Option<IndexId>,
    /// The generation is the namespace's built-in label lookup's.
    pub builtin: bool,
    /// This member's installation holding the copy; `None` before anything
    /// was written to or read from it here.
    pub installation: Option<u64>,
    /// Its use guard is stored in this run: it has been used as evidence.
    pub guarded: bool,
    /// Found disagreeing with the records here: it answers from the records
    /// until a check verifies it.
    pub unfit: bool,
    /// The finding is stored and survives a restart on its own; `false` for
    /// a finding whose mark could not be saved, which the open guard covers.
    pub mark_stored: bool,
}

/// The most reports waiting to be recorded; past it new ones are dropped,
/// the generation stays suspect here, and the maintenance admits the checks
/// they would have started from this member's marks.
const MAX_PENDING_REPORTS: usize = 1024;

/// The most bytes the queue of reports waiting to be recorded holds, as
/// allocated: its slots and the buffers of the reports' tuples. A tuple can
/// be as long as an index key, so the count alone does not bound them. Past
/// it new ones are dropped as past the count. The maintenance takes the
/// queue whole, so the batch it is recording holds at most this as well:
/// the reports hold at most twice this at once.
const MAX_PENDING_REPORT_BYTES: usize = 4 << 20;

/// The bytes the tuple of a report holds, as allocated.
fn report_bytes(report: &IntegrityReport) -> usize {
    match &report.found {
        Mismatch::Missing { tuple, .. }
        | Mismatch::Extra { tuple, .. }
        | Mismatch::SourceDuplicate { tuple, .. } => tuple.capacity(),
    }
}

/// The indexes in force, by identity, and the names that bind them.
#[derive(Default)]
struct Catalog {
    by_id: FxHashMap<IndexId, Registered>,
    by_name: FxHashMap<String, IndexId>,
    /// The namespace's label lookup, which every node write maintains: found
    /// without walking the other indexes.
    labels: Option<IndexId>,
    /// How many B-tree indexes have a change of what a type implies being
    /// certified: what every write asks before it judges its labels twice,
    /// answered without walking the indexes.
    proposed_btree: usize,
    /// How many definitions are registered at a stored record whose commit
    /// is not known here: what a member asks after every applied entry
    /// before it looks for them, answered without walking the indexes.
    unknown_revision: usize,
    /// The index whose definition a fold is committing: its writers take the
    /// stored definition, the one registered being behind it from the commit
    /// until it is registered.
    folding: Option<IndexId>,
    /// Changes the active set took in this process: a load that read the
    /// definitions before the latest of them reads them again.
    changes: u64,
}

/// Marks an index whose definition a fold is committing, until dropped
/// ([`IndexRegistry::fold_committing`]).
pub(crate) struct FoldCommitting<'r> {
    registry: &'r IndexRegistry,
}

impl Drop for FoldCommitting<'_> {
    fn drop(&mut self) {
        self.registry.indexes.write().folding = None;
    }
}

/// Whether `def` is a B-tree index with a change of what a type implies
/// being certified for its label.
fn proposes_btree(def: &IndexDefinition) -> bool {
    def.index_type == IndexType::BTree && def.has_proposed()
}

/// Whether `registered` was read at a record whose commit is not known.
fn of_unknown_revision(registered: &Registered) -> bool {
    registered.version == Some(coordinode_storage::engine::UNKNOWN_REVISION)
}

impl Catalog {
    fn insert(&mut self, registered: Registered) {
        self.changes += 1;
        let id = registered.def.id;
        if registered.def.index_type == IndexType::Labels {
            self.labels = Some(id);
        }
        // Counted in before the old one is counted out: never below zero.
        self.proposed_btree += usize::from(proposes_btree(&registered.def));
        self.unknown_revision += usize::from(of_unknown_revision(&registered));
        if let Some(old) = self.by_id.insert(id, registered) {
            self.proposed_btree -= usize::from(proposes_btree(&old.def));
            self.unknown_revision -= usize::from(of_unknown_revision(&old));
            self.unbind(&old.def);
        }
        if let Some(name) = &self.by_id[&id].def.name {
            self.by_name.insert(name.clone(), id);
        }
    }

    fn remove(&mut self, id: IndexId) {
        self.changes += 1;
        if let Some(old) = self.by_id.remove(&id) {
            // It was counted in when inserted.
            self.proposed_btree -= usize::from(proposes_btree(&old.def));
            self.unknown_revision -= usize::from(of_unknown_revision(&old));
            self.unbind(&old.def);
        }
        if self.labels == Some(id) {
            self.labels = None;
        }
    }

    /// The B-tree indexes on `label`, as registered.
    fn btree_for_label(&self, label: &str) -> Vec<Registered> {
        self.by_id
            .values()
            .filter(|r| r.def.label == label && r.def.index_type == IndexType::BTree)
            .cloned()
            .collect()
    }

    /// The label lookup, as registered.
    fn label_lookup(&self) -> Option<&Registered> {
        self.by_id.get(&self.labels?)
    }

    /// Drop `def`'s name binding while it is still `def`'s.
    fn unbind(&mut self, def: &IndexDefinition) {
        if let Some(name) = &def.name
            && self.by_name.get(name) == Some(&def.id)
        {
            self.by_name.remove(name);
        }
    }
}

/// A definition in force, with the version of its stored record when this
/// member read it; `None` for one registered without a stored record.
/// Shared, so the maintenance a write runs takes the definitions it needs
/// without copying them.
#[derive(Debug, Clone)]
struct Registered {
    def: Arc<IndexDefinition>,
    version: Option<u64>,
    /// Whether the use guard of the generation's local copy is stored in
    /// this run: the one load a use pays once it is.
    armed: Arc<AtomicBool>,
}

/// An index in force, as a lookup through it needs it.
#[derive(Debug, Clone)]
pub struct GuardedIndex {
    /// The definition as registered, shared rather than copied: a
    /// correlated lookup takes it once per outer row.
    pub def: Arc<IndexDefinition>,
    /// Whether the use guard of this member's copy of its generation is
    /// stored in this run. A copy is used as evidence only once it is: see
    /// [`IndexRegistry::arm_copy`].
    pub armed: bool,
    /// The version of the stored definition: a snapshot older than it may
    /// read a generation its build had not filled yet. `None` for one
    /// registered without a stored record.
    pub published: Option<u64>,
}

/// A unique value a statement claimed. Kept until the statement commits, so
/// a claim that loses a race can name the node that won it.
#[derive(Debug, Clone)]
pub struct UniqueClaim {
    /// The unique index.
    pub index: IndexDefinition,
    /// The values claimed, one per indexed property.
    pub values: Vec<Value>,
    /// The node that claimed them.
    pub node_id: NodeId,
    /// The index's entries cannot prove the values free: the commit reads
    /// the label's stored nodes for another holder instead.
    pub needs_source_proof: bool,
}

/// Properties of one node changing value: what the index maintenance of a
/// SET, REMOVE or node merge needs to know.
pub struct PropertyChange<'a> {
    /// The node.
    pub node_id: NodeId,
    /// The `valid_from` of the temporal node's version that changes; `None`
    /// for a node that is not temporal.
    pub valid_from: Option<i64>,
    /// Its primary label.
    pub label: &'a str,
    /// The properties that change.
    pub properties: &'a [&'a str],
    /// The node's properties before the change.
    pub before: &'a dyn Fn(&str) -> Option<Value>,
    /// The node's properties after the change.
    pub after: &'a dyn Fn(&str) -> Option<Value>,
    /// Under which interpretations the node carries `label`.
    pub carried: Carried,
}

/// A node, or one version of a temporal node, as it is created, or as it was
/// before it is deleted.
pub struct NodeState<'a> {
    /// The node.
    pub node_id: NodeId,
    /// The version's `valid_from` for a temporal node; `None` for a node
    /// that is not temporal.
    pub valid_from: Option<i64>,
    /// The label whose indexes are maintained.
    pub label: &'a str,
    /// Its properties.
    pub value_of: &'a dyn Fn(&str) -> Option<Value>,
    /// Under which interpretations the node carries `label`.
    pub carried: Carried,
}

/// Under which interpretations a node carries a label: the facts in force,
/// and the candidate of a change of what a type implies being certified.
/// Both while none is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Carried {
    /// Under the facts in force.
    pub in_force: bool,
    /// Under the candidate.
    pub candidate: bool,
}

impl Carried {
    /// A label both interpretations give the node.
    pub const SETTLED: Self = Self {
        in_force: true,
        candidate: true,
    };
}

impl NodeState<'_> {
    /// Whose entries the state holds: the node, or its version.
    fn owner(&self) -> EntryOwner {
        EntryOwner {
            node_id: self.node_id.as_raw(),
            valid_from: self.valid_from,
        }
    }
}

/// The field id a property name is bound to now, which a DERIVED effect is
/// sealed with.
pub type FieldOf<'a> = &'a dyn Fn(&str) -> Option<u32>;

/// A write that would give a unique index's value a second holder.
#[derive(Debug, Clone, thiserror::Error)]
#[error(
    "unique constraint violated on index `{index_name}`: property `{property}` already has \
     value {value:?} (node {})",
    .holder.to_element_id()
)]
pub struct UniqueViolation {
    /// The unique index.
    pub index_name: String,
    /// The indexed properties, comma-separated.
    pub property: String,
    /// The value, or the list of values of a compound index.
    pub value: Value,
    /// The node that holds the value.
    pub holder: NodeId,
}

/// Why maintaining an index failed.
#[derive(Debug, thiserror::Error)]
pub enum IndexWriteError {
    /// The write would break a unique index.
    #[error(transparent)]
    Unique(#[from] UniqueViolation),
    /// The index store failed.
    #[error(transparent)]
    Store(#[from] StoreError),
}

impl UniqueViolation {
    /// The violation of `index` by `values`, held by `holder`.
    pub fn new(index: &IndexDefinition, values: &[Value], holder: NodeId) -> Self {
        Self {
            index_name: index.to_string(),
            property: index.properties.join(","),
            value: match values {
                [one] => one.clone(),
                many => Value::Array(many.to_vec()),
            },
            holder,
        }
    }
}

/// The values `index` holds for a node whose properties `value_of` answers,
/// or `None` when the node has no entry in it: a sparse index skips a node
/// missing any indexed property, a partial index one its filter rejects.
fn entry_values(
    index: &IndexDefinition,
    value_of: &dyn Fn(&str) -> Option<Value>,
) -> Option<Vec<Value>> {
    let values: Vec<Value> = index
        .properties
        .iter()
        .map(|p| value_of(p).unwrap_or(Value::Null))
        .collect();
    if index.sparse && values.iter().any(Value::is_null) {
        return None;
    }
    if let Some(filter) = &index.filter {
        let property = filter.property();
        let tested = [(
            property.to_string(),
            value_of(property).unwrap_or(Value::Null),
        )];
        if !filter.matches(&tested) {
            return None;
        }
    }
    Some(values)
}

/// A property lookup over a list of `(name, value)` pairs.
pub fn props_lookup(props: &[(String, Value)]) -> impl Fn(&str) -> Option<Value> + '_ {
    move |name| {
        props
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.clone())
    }
}

impl IndexRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self {
            indexes: parking_lot::RwLock::new(Catalog::default()),
            integrity: parking_lot::Mutex::new(IntegrityView::default()),
            any_suspect: AtomicBool::new(false),
            reported: parking_lot::Condvar::new(),
            marks: parking_lot::Mutex::new(()),
            arming: parking_lot::Mutex::new(()),
            recovery_flushes: AtomicU64::new(0),
            #[cfg(test)]
            after_mark_removed: parking_lot::Mutex::new(None),
            #[cfg(test)]
            after_catalog_read: parking_lot::Mutex::new(None),
        }
    }

    /// Record that an entry of `index` was found disagreeing with the record
    /// it names, as `found` says: from now on its generation proves no
    /// lookup complete and no unique value free on this member, and the
    /// report waits for the maintenance that records it in the catalog and
    /// checks the generation. A read or a write that finds one reports it;
    /// neither changes an entry or a record for it.
    ///
    /// The finding is stored in `engine` before this returns, whatever the
    /// free-space reserve says, so a restart keeps answering from the
    /// records. A copy is used only under its stored use guard, so a finding
    /// whose mark cannot be written is covered by that guard: the copy stays
    /// unfit in this process and the guard is never closed, which makes the
    /// next open verify the copy. The decision that a mark is stored is taken
    /// in the same order as a check lifting it, so a finding made while a
    /// check removes the mark returns only after the mark is stored again.
    pub fn report_mismatch(
        &self,
        engine: &StorageEngine,
        index: &IndexDefinition,
        found: Mismatch,
    ) {
        {
            let mut view = self.integrity.lock();
            view.last_revision += 1;
            let revision = view.last_revision;
            view.epochs.insert(index.generation, revision);
            let mark = view.local.entry(index.generation).or_insert(LocalMark {
                revision,
                state: MarkState::Unwritten,
            });
            mark.revision = revision;
            if mark.state == MarkState::Unwritten {
                tracing::warn!(
                    index = %index,
                    generation = index.generation.as_raw(),
                    ?found,
                    "an index entry disagrees with the record it names; lookups in this \
                     index generation answer from the stored records until it is checked"
                );
            }
            let report = IntegrityReport {
                index: index.id,
                generation: index.generation,
                found,
            };
            let bytes = report_bytes(&report);
            // The queue's slots once this report is in: grown here, by as
            // many as it holds (four at least), so the growth is known
            // before it is made.
            let (len, capacity) = (view.reports.len(), view.reports.capacity());
            let grow = if len == capacity { len.max(4) } else { 0 };
            let slots = (capacity + grow) * core::mem::size_of::<IntegrityReport>();
            if view.reports.contains(&report) {
                // Already queued; this copy is dropped.
            } else if len < MAX_PENDING_REPORTS
                && slots + view.report_bytes + bytes <= MAX_PENDING_REPORT_BYTES
            {
                view.reports.reserve_exact(grow);
                view.report_bytes += bytes;
                view.reports.push(report);
            } else {
                view.overflowed = true;
            }
            self.any_suspect.store(true, Ordering::Release);
            self.reported.notify_all();
        }
        self.store_mark(engine, index.generation);
    }

    /// Store the mark of `generation` if it waits to be. Taken in the order
    /// of [`Self::verified_here`]: what it finds is what a lift left.
    fn store_mark(&self, engine: &StorageEngine, generation: GenerationId) {
        let _order = self.marks.lock();
        let state = self
            .integrity
            .lock()
            .local
            .get(&generation)
            .map(|m| m.state);
        if state == Some(MarkState::Unwritten) {
            self.write_mark(engine, generation);
        }
    }

    /// Write and flush the mark of `generation`'s copy, under the order
    /// lock. Recovery state, written below the free-space reserve too; a
    /// failure leaves its durability unknown, never retried.
    fn write_mark(&self, engine: &StorageEngine, generation: GenerationId) {
        let store = LocalIndexStore::new(engine);
        self.recovery_flushes.fetch_add(1, Ordering::Relaxed);
        let result = store
            .bind_local_copy(generation)
            .and_then(|copy| store.mark_unfit_here(copy));
        let state = match &result {
            Ok(()) => MarkState::Stored,
            Err(_) => MarkState::Unknown,
        };
        if let Some(mark) = self.integrity.lock().local.get_mut(&generation) {
            mark.state = state;
        }
        if let Err(error) = result {
            tracing::error!(
                generation = generation.as_raw(),
                %error,
                "could not store that this member's index copy disagrees with the records; \
                 it stays unfit in this process, and its use guard stays open so the next \
                 open verifies it"
            );
        }
    }

    /// The generations this member found its copy of unfit, for the
    /// maintenance to admit their checks from when reports were dropped or
    /// the marks were read back after a restart.
    pub fn unfit_here(&self) -> Vec<GenerationId> {
        self.integrity.lock().local.keys().copied().collect()
    }

    /// The index that serves from `generation` now, if one does.
    pub fn index_of_generation(&self, generation: GenerationId) -> Option<IndexId> {
        self.indexes
            .read()
            .by_id
            .values()
            .find(|r| r.def.generation == generation)
            .map(|r| r.def.id)
    }

    /// Whether a report was dropped at the bound since the last call.
    pub fn take_overflow(&self) -> bool {
        core::mem::take(&mut self.integrity.lock().overflowed)
    }

    /// Whether an entry of `generation` is known to disagree with its record,
    /// here or per the catalog.
    pub fn is_suspect(&self, generation: GenerationId) -> bool {
        if !self.any_suspect.load(core::sync::atomic::Ordering::Acquire) {
            return false;
        }
        let view = self.integrity.lock();
        view.recorded.contains(&generation) || view.local.contains_key(&generation)
    }

    /// The revision of this member's latest finding against `generation`, or
    /// `0` when it has none: what a check's pass takes before it reads.
    pub fn local_revision(&self, generation: GenerationId) -> u64 {
        self.integrity
            .lock()
            .local
            .get(&generation)
            .map_or(0, |m| m.revision)
    }

    /// The reports waiting to be recorded, taken from the queue, waiting up
    /// to `timeout` for one when there is none.
    pub fn take_reports(&self, timeout: core::time::Duration) -> Vec<IntegrityReport> {
        let mut view = self.integrity.lock();
        if view.reports.is_empty() {
            self.reported.wait_for(&mut view, timeout);
        }
        view.report_bytes = 0;
        core::mem::take(&mut view.reports)
    }

    /// Wake whoever waits in [`Self::take_reports`], as a shutdown does.
    pub fn wake_reporters(&self) {
        let _view = self.integrity.lock();
        self.reported.notify_all();
    }

    /// Bring the suspect set in line with the catalog's integrity
    /// records: a generation recorded suspect stays so until a check
    /// verifies it. A suspicion found here is about this member's copy and
    /// is left alone: a verified record proves the copy of the member that
    /// checked. What an earlier reading found never replaces what a later one
    /// did.
    ///
    /// # Errors
    ///
    /// The records cannot be read.
    pub fn load_integrity(&self, engine: &StorageEngine) -> Result<(), StoreError> {
        let store = LocalIndexStore::new(engine);
        loop {
            // Read without the lock lookups take; one that took its records
            // meanwhile may have read later ones, so they are read again.
            let loads = self.integrity.lock().loads;
            let states = store.integrity_states()?;
            #[cfg(test)]
            self.catalog_read(CatalogPart::Integrity);
            let mut view = self.integrity.lock();
            if view.loads == loads {
                self.take_integrity(&mut view, &states);
                return Ok(());
            }
        }
    }

    /// Take `states` as the catalog's integrity records.
    #[cfg(test)]
    fn apply_integrity(&self, states: &[IntegrityState]) {
        self.take_integrity(&mut self.integrity.lock(), states);
    }

    fn take_integrity(&self, view: &mut IntegrityView, states: &[IntegrityState]) {
        view.loads += 1;
        view.recorded = states
            .iter()
            .filter(|r| r.integrity == Integrity::Suspect)
            .map(|r| r.generation)
            .collect();
        view.trusted_from = states
            .iter()
            .filter(|r| r.integrity == Integrity::Verified)
            .filter_map(|r| r.trusted_from.map(|ts| (r.generation, ts)))
            .collect();
        self.refresh_any_suspect(view);
    }

    /// Read back the copies this member stored as found disagreeing with the
    /// records.
    fn load_unfit_here(&self, engine: &StorageEngine) -> Result<(), StoreError> {
        let store = LocalIndexStore::new(engine);
        let (copies, mut view) = loop {
            // A copy verified since the marks were read has its mark gone, so
            // they are read again after any finding or verification.
            let revision = self.integrity.lock().last_revision;
            let copies = store.list_unfit_here()?;
            #[cfg(test)]
            self.catalog_read(CatalogPart::UnfitHere);
            if copies.is_empty() {
                return Ok(());
            }
            let view = self.integrity.lock();
            if view.last_revision == revision {
                break (copies, view);
            }
        };
        let mut new = false;
        for copy in copies {
            if view.local.contains_key(&copy.generation) {
                continue;
            }
            view.last_revision += 1;
            let revision = view.last_revision;
            view.epochs.insert(copy.generation, revision);
            view.local.insert(
                copy.generation,
                LocalMark {
                    revision,
                    state: MarkState::Stored,
                },
            );
            new = true;
        }
        if new {
            // No report names these (a transfer or an earlier run stored
            // them): the maintenance admits their checks from the marks.
            view.overflowed = true;
            self.reported.notify_all();
        }
        self.refresh_any_suspect(&view);
        Ok(())
    }

    /// A check's pass read this member's copy of `def`'s generation from its
    /// start, at the snapshot `verified_at`, and found it agreeing with the
    /// records both ways, after taking `revision`: the mark, if any, is
    /// lifted, in memory and in `engine`, and the proof is kept in its place
    /// for a later transfer of the copy to carry, unless a disagreement was
    /// found here since. Returns whether the copy was proved.
    ///
    /// A finding made while the mark is being removed waits for this to
    /// finish (the same order lock decides whether a mark is stored), and
    /// this stores its mark again before letting it go on.
    ///
    /// # Errors
    ///
    /// The stored mark could not be removed: the copy stays unfit here.
    pub fn verified_here(
        &self,
        engine: &StorageEngine,
        def: &IndexDefinition,
        revision: u64,
        verified_at: u64,
    ) -> Result<bool, StoreError> {
        let generation = def.generation;
        let _order = self.marks.lock();
        {
            let view = self.integrity.lock();
            // A mark of unknown stored state proves nothing by touching the
            // disk again: the copy stays unfit here, under its open guard.
            if view
                .local
                .get(&generation)
                .is_some_and(|m| m.revision != revision || m.state == MarkState::Unknown)
            {
                return Ok(false);
            }
        }
        // Removed from storage first. A failure leaves the copy unfit, and
        // the stored mark of unknown state: the removal may have reached the
        // disk, so the mark no longer counts as stored and is never written
        // again.
        self.recovery_flushes.fetch_add(1, Ordering::Relaxed);
        let store = LocalIndexStore::new(engine);
        let recorded = store.bind_local_copy(generation).and_then(|copy| {
            store.record_verified_here(
                generation,
                coordinode_modality::CopyQualification {
                    installation: copy.installation,
                    layout: def.layout,
                    maintenance: def.maintenance,
                    verified_at,
                },
            )
        });
        if let Err(source) = recorded {
            if let Some(mark) = self.integrity.lock().local.get_mut(&generation) {
                mark.state = MarkState::Unknown;
            }
            tracing::error!(
                generation = generation.as_raw(),
                error = %source,
                "could not remove the mark of a verified index copy; its stored state is \
                 unknown and the copy stays unfit here"
            );
            return Err(source);
        }
        #[cfg(test)]
        if let Some(hook) = self.after_mark_removed.lock().as_ref() {
            hook();
        }
        let mut view = self.integrity.lock();
        match view.local.get_mut(&generation) {
            Some(mark) if mark.revision != revision => {
                // A finding arrived during the removal: the stored copy it
                // relied on is gone, so it is written again while the finding
                // still waits on the order lock.
                mark.state = MarkState::Unwritten;
                drop(view);
                self.write_mark(engine, generation);
                Ok(false)
            }
            _ => {
                view.local.remove(&generation);
                view.last_revision += 1;
                let epoch = view.last_revision;
                view.epochs.insert(generation, epoch);
                self.refresh_any_suspect(&view);
                Ok(true)
            }
        }
    }

    /// Where this member's proof of its copy of `generation` stands: equal
    /// readings mean no finding against the copy and no new proof of it came
    /// between them. `0` while neither ever happened in this process.
    pub fn copy_epoch(&self, generation: GenerationId) -> u64 {
        self.integrity
            .lock()
            .epochs
            .get(&generation)
            .copied()
            .unwrap_or(0)
    }

    fn refresh_any_suspect(&self, view: &IntegrityView) {
        self.any_suspect.store(
            !view.recorded.is_empty() || !view.local.is_empty() || !view.trusted_from.is_empty(),
            Ordering::Release,
        );
    }

    /// Whether `generation` proves a lookup complete for a read at
    /// `read_ts`: not suspect, and, when it was once damaged and verified
    /// since, not read at a snapshot older than its verification.
    pub fn answers_at(&self, generation: GenerationId, read_ts: u64) -> bool {
        if !self.any_suspect.load(Ordering::Acquire) {
            return true;
        }
        let view = self.integrity.lock();
        if view.recorded.contains(&generation) || view.local.contains_key(&generation) {
            return false;
        }
        view.trusted_from
            .get(&generation)
            .is_none_or(|from| read_ts >= *from)
    }

    /// This member's copies of the B-tree and label lookup generations it
    /// serves, uses or found unfit, in generation order. The list is charged
    /// to `paid` before it grows.
    ///
    /// # Errors
    ///
    /// The budget refuses the list.
    pub(crate) fn local_copies(
        &self,
        engine: &StorageEngine,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<Vec<LocalCopyStatus>, BudgetStop> {
        let listed = |generation, index, builtin| LocalCopyStatus {
            generation,
            index,
            builtin,
            installation: None,
            guarded: false,
            unfit: false,
            mark_stored: false,
        };
        let mut copies = Vec::new();
        for r in self.indexes.read().by_id.values() {
            if matches!(r.def.index_type, IndexType::BTree | IndexType::Labels) {
                let builtin = r.def.index_type == IndexType::Labels;
                let copy = listed(r.def.generation, Some(r.def.id), builtin);
                push_charged(&mut copies, copy, paid)?;
            }
        }
        let view = self.integrity.lock();
        let armed = view.armed.iter().map(|c| c.generation);
        for generation in view.local.keys().copied().chain(armed) {
            push_charged(&mut copies, listed(generation, None, false), paid)?;
        }
        // The entry naming its index first, so it is the one kept.
        copies.sort_unstable_by_key(|c| (c.generation, c.index.is_none()));
        copies.dedup_by_key(|c| c.generation);
        for copy in &mut copies {
            let generation = copy.generation;
            copy.installation = engine.installation_of(generation);
            copy.guarded = copy.installation.is_some_and(|installation| {
                view.armed.contains(&LocalCopy {
                    generation,
                    installation,
                })
            });
            let mark = view.local.get(&generation);
            copy.unfit = mark.is_some();
            copy.mark_stored = mark.is_some_and(|m| m.state == MarkState::Stored);
        }
        Ok(copies)
    }

    /// This member's findings against its copies as they stand in this
    /// process, stored or not, each with its revision: what a capture of
    /// the store cannot read from the store itself.
    pub fn findings(&self) -> Vec<(GenerationId, u64)> {
        self.integrity
            .lock()
            .local
            .iter()
            .map(|(generation, mark)| (*generation, mark.revision))
            .collect()
    }

    /// Flushes of this member's recovery state (use guards and marks) made
    /// so far: one per guard batch, mark and mark removal. Lookups that use
    /// an armed copy make none.
    pub fn recovery_flushes(&self) -> u64 {
        self.recovery_flushes.load(Ordering::Relaxed)
    }

    /// At open, before the registry is loaded or any copy used: every use
    /// guard an earlier run left standing turns its copy unfit here, since
    /// that run may have found damage it never stored; the copy answers from
    /// the records until a check verifies it. Guards and marks of copies no
    /// longer installed go. A guard that cannot be turned into a mark stays
    /// on disk and its copy is unfit in this process all the same.
    ///
    /// # Errors
    ///
    /// The guards could not be read or decoded: no copy is known to be safe.
    pub fn recover_local_guards(&self, engine: &StorageEngine) -> Result<(), StoreError> {
        // A transfer installed before this namespace's index layer opened:
        // the inventory it kept is taken now, and with none kept no copy it
        // brought counts as proved.
        if let Some(inventory) = engine.index_transfer_inventory()? {
            // The install is over: a recovery record like any other.
            let room = &RecordRoom::BESIDE_PROMISES;
            super::transfer::take_inventory(engine, inventory.as_deref(), room)?;
            self.recovery_flushes.fetch_add(1, Ordering::Relaxed);
        }
        let store = LocalIndexStore::new(engine);
        match store.recover_armed_here() {
            Ok(marked) => {
                if !marked.is_empty() {
                    self.recovery_flushes.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(
                        copies = marked.len(),
                        "index copies in use when this member last stopped without closing \
                         them answer from the records until they are checked"
                    );
                }
                Ok(())
            }
            Err(error) => {
                let armed = store.list_armed_here()?;
                tracing::error!(
                    %error,
                    copies = armed.len(),
                    "could not store the marks of index copies an earlier run left in use; \
                     they answer from the records in this process and stay guarded on disk"
                );
                let mut view = self.integrity.lock();
                for copy in armed {
                    view.last_revision += 1;
                    let revision = view.last_revision;
                    view.epochs.insert(copy.generation, revision);
                    view.local.insert(
                        copy.generation,
                        LocalMark {
                            revision,
                            state: MarkState::Unknown,
                        },
                    );
                }
                self.refresh_any_suspect(&view);
                Ok(())
            }
        }
    }

    /// Whether this member's copy of `generation` may serve as evidence: its
    /// use guard is stored in this run, stored now if it was not. `armed` is
    /// the flag of the definition the caller holds; a set flag is the whole
    /// cost of a use after the first.
    ///
    /// The generations waiting at the same time are armed in one flush. A
    /// guard whose write fails leaves the copy unused for the rest of the
    /// run, without trying the write again.
    fn use_copy(
        &self,
        engine: &StorageEngine,
        generation: GenerationId,
        armed: &AtomicBool,
    ) -> bool {
        if armed.load(Ordering::Acquire) {
            return true;
        }
        self.arm(engine, generation)
    }

    /// Store the use guard of `generation`'s copy, with those of every other
    /// generation waiting for theirs. Whether the copy is armed.
    fn arm(&self, engine: &StorageEngine, generation: GenerationId) -> bool {
        {
            let mut view = self.integrity.lock();
            if view.armed_generations.contains(&generation) {
                drop(view);
                self.set_armed_flags(&[generation]);
                return true;
            }
            if view.closing || view.unarmable.contains(&generation) {
                return false;
            }
            view.to_arm.insert(generation);
        }
        let _arming = self.arming.lock();
        let wanted: Vec<GenerationId> = {
            let mut view = self.integrity.lock();
            if view.armed_generations.contains(&generation) {
                drop(view);
                self.set_armed_flags(&[generation]);
                return true;
            }
            if view.closing {
                return false;
            }
            view.to_arm.drain().collect()
        };
        let store = LocalIndexStore::new(engine);
        let copies: Result<Vec<LocalCopy>, StoreError> =
            wanted.iter().map(|g| store.bind_local_copy(*g)).collect();
        let (copies, stored) = match copies {
            Ok(copies) => {
                self.recovery_flushes.fetch_add(1, Ordering::Relaxed);
                let stored = store.arm_here(&copies);
                (copies, stored)
            }
            Err(e) => (Vec::new(), Err(e)),
        };
        let armed: Vec<GenerationId> = {
            let mut view = self.integrity.lock();
            match &stored {
                Ok(()) => {
                    for copy in &copies {
                        view.armed.insert(*copy);
                        view.armed_generations.insert(copy.generation);
                    }
                }
                Err(_) => view.unarmable.extend(wanted.iter().copied()),
            }
            wanted
                .iter()
                .copied()
                .filter(|g| view.armed_generations.contains(g))
                .collect()
        };
        if let Err(error) = stored {
            tracing::error!(
                %error,
                generations = ?wanted.iter().map(|g| g.as_raw()).collect::<Vec<_>>(),
                "could not store the use guards of index copies; they answer from the \
                 records for the rest of this run"
            );
        }
        self.set_armed_flags(&armed);
        armed.contains(&generation)
    }

    /// Set the armed flag of every definition serving from `generations`.
    fn set_armed_flags(&self, generations: &[GenerationId]) {
        if generations.is_empty() {
            return;
        }
        for registered in self.indexes.read().by_id.values() {
            if generations.contains(&registered.def.generation) {
                registered.armed.store(true, Ordering::Release);
            }
        }
    }

    /// Store the use guard of the replacement being prepared for
    /// `generation`'s copy, before it is published: once it serves, it serves
    /// guarded. Its flag is set by the publication's next use.
    ///
    /// # Errors
    ///
    /// No replacement is being prepared, the guards are closing, or the
    /// guard could not be stored: the replacement must not be published.
    pub fn arm_replacement(
        &self,
        engine: &StorageEngine,
        generation: GenerationId,
    ) -> Result<LocalCopy, StoreError> {
        let copy = engine
            .staging_installation_of(generation)
            .map(|installation| LocalCopy {
                generation,
                installation,
            })
            .ok_or_else(|| {
                StoreError::Storage(StorageError::InstallationCatalog(format!(
                    "generation {} has no replacement in preparation to guard",
                    generation.as_raw()
                )))
            })?;
        let _arming = self.arming.lock();
        if self.integrity.lock().closing {
            return Err(StoreError::Storage(StorageError::Io(
                "the index copies' guards are closing".into(),
            )));
        }
        self.recovery_flushes.fetch_add(1, Ordering::Relaxed);
        LocalIndexStore::new(engine).arm_here(&[copy])?;
        self.integrity.lock().armed.insert(copy);
        Ok(copy)
    }

    /// The replacement `copy`, guarded with [`Self::arm_replacement`], is
    /// published: reads of its generation resolve to it now.
    pub fn replacement_published(&self, copy: LocalCopy) {
        let mut view = self.integrity.lock();
        if view.armed.contains(&copy) {
            view.armed_generations.insert(copy.generation);
        }
    }

    /// Close the use guards of this run, as a clean stop does once nothing
    /// uses a copy: from this call on no copy is armed or used as evidence.
    /// A copy whose finding could not be stored keeps its guard, so the next
    /// open verifies it; every other finding is already in its stored mark.
    /// A guard whose removal fails stands, with the same effect.
    ///
    /// Call after every statement, check and build of this run has ended.
    pub fn close_local_guards(&self, engine: &StorageEngine) {
        let _arming = self.arming.lock();
        let closable: Vec<LocalCopy> = {
            let mut view = self.integrity.lock();
            view.closing = true;
            view.armed_generations.clear();
            let open: FxHashSet<GenerationId> = view
                .local
                .iter()
                .filter(|(_, m)| m.state != MarkState::Stored)
                .map(|(g, _)| *g)
                .collect();
            view.armed
                .iter()
                .copied()
                .filter(|copy| !open.contains(&copy.generation))
                .collect()
        };
        for registered in self.indexes.read().by_id.values() {
            registered.armed.store(false, Ordering::Release);
        }
        if closable.is_empty() {
            return;
        }
        self.recovery_flushes.fetch_add(1, Ordering::Relaxed);
        match LocalIndexStore::new(engine).disarm_here(&closable) {
            Ok(()) => {
                let mut view = self.integrity.lock();
                for copy in &closable {
                    view.armed.remove(copy);
                }
            }
            Err(error) => tracing::error!(
                %error,
                "could not close the use guards of index copies; the next open verifies them"
            ),
        }
    }

    /// Make `index` active in this process without a stored record to bind
    /// writers to: for a context that has none.
    pub fn register_in_memory(&self, index: IndexDefinition) {
        self.insert(index, None);
    }

    /// Make `index` active in this process as its stored record now stands,
    /// after the statement that published it: writers bind their effects to
    /// that record's version.
    ///
    /// # Errors
    ///
    /// A storage failure reading the record's version.
    pub fn register_published(
        &self,
        engine: &StorageEngine,
        index: IndexId,
    ) -> Result<(), StorageError> {
        // Read under the lock a DROP's `unregister` takes after its commit:
        // a DROP committed before this read leaves no record and the index
        // is not brought back; one committed after it removes the entry.
        let mut indexes = self.indexes.write();
        // The definition registered is the one stored now, with its own
        // version, both from one stored value: another executor may have
        // changed the index since it was published, and the published
        // definition must not take the later version.
        let stored = LocalIndexStore::new(engine)
            .definition_versioned(index)
            .map_err(|e| match e {
                StoreError::Storage(e) => e,
                other => StorageError::Serialization(other.to_string()),
            })?;
        let Some((def, version)) = stored else {
            return Ok(());
        };
        self.admit_published(&indexes, core::iter::once(&def));
        indexes.insert(self.registered(def, Some(version)));
        Ok(())
    }

    /// Have the maintenance admit the check of each of `defs` that serves
    /// from now on, `before` not having served from its generation, and whose
    /// copy was marked unfit here while it was being built: no check of it
    /// could run then.
    fn admit_published<'d>(
        &self,
        before: &Catalog,
        defs: impl Iterator<Item = &'d IndexDefinition>,
    ) {
        if !self.any_suspect.load(Ordering::Acquire) {
            return;
        }
        let serves = |d: &IndexDefinition| {
            d.index_type == IndexType::BTree && d.state == coordinode_modality::IndexState::Ready
        };
        let mut view = self.integrity.lock();
        for def in defs {
            if serves(def)
                && view.local.contains_key(&def.generation)
                && !before
                    .by_id
                    .get(&def.id)
                    .is_some_and(|r| r.def.generation == def.generation && serves(&r.def))
            {
                view.overflowed = true;
            }
        }
        if view.overflowed {
            self.reported.notify_all();
        }
    }

    /// Have the writers of index `id` take its stored definition instead of
    /// the registered one until the returned mark is dropped: held by the
    /// fold, one at a time, from before the commit that changes the
    /// definition until the changed one is registered.
    pub(crate) fn fold_committing(&self, id: IndexId) -> FoldCommitting<'_> {
        self.indexes.write().folding = Some(id);
        FoldCommitting { registry: self }
    }

    fn insert(&self, def: IndexDefinition, version: Option<u64>) {
        let mut indexes = self.indexes.write();
        self.admit_published(&indexes, core::iter::once(&def));
        indexes.insert(self.registered(def, version));
    }

    /// `def` as registered, armed when its generation's copy is.
    fn registered(&self, def: IndexDefinition, version: Option<u64>) -> Registered {
        let armed = self
            .integrity
            .lock()
            .armed_generations
            .contains(&def.generation);
        Registered {
            def: Arc::new(def),
            version,
            armed: Arc::new(AtomicBool::new(armed)),
        }
    }

    /// Stop maintaining the index `id` in this process.
    pub fn unregister(&self, id: IndexId) {
        self.indexes.write().remove(id);
    }

    /// Run the hook a test left for `part`, now read.
    #[cfg(test)]
    fn catalog_read(&self, part: CatalogPart) {
        // Taken out while it runs: it may load the catalog itself.
        let hook = self.after_catalog_read.lock().take_if(|(p, _)| *p == part);
        if let Some((_, hook)) = hook {
            hook();
        }
    }

    /// Replace the active set with the definitions stored in the schema
    /// partition, and the suspect generations with the catalog's integrity
    /// records. A member that applied another member's CREATE or DROP INDEX,
    /// or a check's outcome, picks it up here. Every type is listed, so
    /// planning and advice see every index; only B-tree indexes have entries
    /// maintained here.
    pub fn load_all(&self, engine: &StorageEngine) -> Result<(), StorageError> {
        let store = LocalIndexStore::new(engine);
        let storage = |e| match e {
            StoreError::Storage(e) => e,
            other => StorageError::Serialization(other.to_string()),
        };
        self.load_integrity(engine).map_err(storage)?;
        // This member's own marks survive a restart. A generation that left
        // the catalog keeps its mark: a reader pinned to an older snapshot,
        // plan or cursor may still reach its entries, and nothing records
        // when the last such reader is gone.
        self.load_unfit_here(engine).map_err(storage)?;
        loop {
            // Read without the lock lookups take; a change that landed
            // meanwhile may be later than what was read, so the definitions
            // are read again.
            let changes = self.indexes.read().changes;
            let mut loaded = Catalog::default();
            for listed in super::ops::list_index_definitions(engine)? {
                // The definition and its version from one stored value: read
                // apart, a publication landing between the two reads would
                // bind writers of the earlier definition to the later
                // version. One whose commit is not known binds its writers to
                // it staying so.
                let Some((def, version)) =
                    store.definition_versioned(listed.id).map_err(storage)?
                else {
                    continue;
                };
                loaded.insert(self.registered(def, Some(version)));
            }
            #[cfg(test)]
            self.catalog_read(CatalogPart::Definitions);
            let mut indexes = self.indexes.write();
            if indexes.changes == changes {
                loaded.changes = changes + 1;
                loaded.folding = indexes.folding;
                self.admit_published(&indexes, loaded.by_id.values().map(|r| &*r.def));
                *indexes = loaded;
                return Ok(());
            }
        }
    }

    /// The labels of the B-tree indexes with parts kept apart: a node being
    /// removed may hold an entry in one of them under a label it does not
    /// carry under the facts in force.
    pub fn btree_labels_with_parts(&self) -> Vec<String> {
        let indexes = self.indexes.read();
        let mut labels: Vec<String> = indexes
            .by_id
            .values()
            .filter(|r| r.def.index_type == IndexType::BTree && !r.def.selection.is_empty())
            .map(|r| r.def.label.clone())
            .collect();
        labels.sort_unstable();
        labels.dedup();
        labels
    }

    /// Whether some B-tree index has a change of what a type implies being
    /// certified for its label: while one has, a writer judges the labels
    /// it maintains under the candidate as well.
    pub fn has_proposed_btree(&self) -> bool {
        self.indexes.read().proposed_btree > 0
    }

    /// The B-tree indexes on `label`: the ones whose entries this registry
    /// maintains.
    fn btree_for_label(&self, label: &str) -> Vec<Registered> {
        self.indexes.read().btree_for_label(label)
    }

    /// [`Self::btree_for_label`] for a write, which binds to what it gets:
    /// an index a fold is committing is taken as stored.
    fn btree_to_write(
        &self,
        engine: &StorageEngine,
        label: &str,
    ) -> Result<Vec<Registered>, StoreError> {
        let (mut found, folding) = {
            let catalog = self.indexes.read();
            (catalog.btree_for_label(label), catalog.folding)
        };
        if let Some(id) = folding
            && let Some(at) = found.iter().position(|r| r.def.id == id)
        {
            match LocalIndexStore::new(engine).definition_versioned(id)? {
                Some((def, version)) => found[at] = self.registered(def, Some(version)),
                None => drop(found.remove(at)),
            }
        }
        Ok(found)
    }

    /// The indexes matching `keep` (owned clones).
    fn defs_where(&self, keep: impl Fn(&IndexDefinition) -> bool) -> Vec<IndexDefinition> {
        self.indexes
            .read()
            .by_id
            .values()
            .filter(|r| keep(&r.def))
            .map(|r| IndexDefinition::clone(&r.def))
            .collect()
    }

    /// Get all indexes for a specific label (returns owned clones).
    pub fn indexes_for_label(&self, label: &str) -> Vec<IndexDefinition> {
        self.defs_where(|idx| idx.label == label)
    }

    /// Get all indexes that cover a specific label + property (returns owned clones).
    pub fn indexes_for_property(&self, label: &str, property: &str) -> Vec<IndexDefinition> {
        self.defs_where(|idx| idx.label == label && idx.properties.iter().any(|p| p == property))
    }

    /// What `look` makes of the indexes covering `property` of `label`,
    /// borrowed under the catalog's read lock: no definition is copied for
    /// a reader that keeps only a few of their fields.
    pub fn look_at_property<R>(
        &self,
        label: &str,
        property: &str,
        look: impl FnOnce(&mut dyn Iterator<Item = &IndexDefinition>) -> R,
    ) -> R {
        let catalog = self.indexes.read();
        let mut covering = catalog
            .by_id
            .values()
            .map(|r| &*r.def)
            .filter(|idx| idx.label == label && idx.properties.iter().any(|p| p == property));
        look(&mut covering)
    }

    /// What `look` makes of the index `id`, borrowed under the catalog's
    /// read lock (`None` when no index has that id).
    pub fn look_at<R>(&self, id: IndexId, look: impl FnOnce(Option<&IndexDefinition>) -> R) -> R {
        let catalog = self.indexes.read();
        look(catalog.by_id.get(&id).map(|r| &*r.def))
    }

    /// The index the name `name` binds (owned clone).
    pub fn get(&self, name: &str) -> Option<IndexDefinition> {
        let catalog = self.indexes.read();
        let id = catalog.by_name.get(name)?;
        catalog
            .by_id
            .get(id)
            .map(|r| IndexDefinition::clone(&r.def))
    }

    /// The index `id` (owned clone).
    pub fn get_by_id(&self, id: IndexId) -> Option<IndexDefinition> {
        self.indexes
            .read()
            .by_id
            .get(&id)
            .map(|r| IndexDefinition::clone(&r.def))
    }

    /// The index `id` as a lookup uses it: see [`GuardedIndex`].
    pub fn get_guarded(&self, id: IndexId) -> Option<GuardedIndex> {
        let catalog = self.indexes.read();
        let registered = catalog.by_id.get(&id)?;
        Some(GuardedIndex {
            def: Arc::clone(&registered.def),
            armed: registered.armed.load(Ordering::Acquire),
            published: registered.version,
        })
    }

    /// Store the use guard of this member's copy of `generation`, together
    /// with those of every generation waiting at the same time, before the
    /// copy is first used as evidence in this run. Whether it is armed: a
    /// copy whose guard cannot be stored never serves, and the write is not
    /// tried again in this run.
    pub fn arm_copy(&self, engine: &StorageEngine, generation: GenerationId) -> bool {
        self.arm(engine, generation)
    }

    /// The active definitions whose commit is not known here: the ones a
    /// writer binding to them is refused for until they are written again.
    pub fn of_unknown_revision(&self) -> Vec<IndexDefinition> {
        let catalog = self.indexes.read();
        if catalog.unknown_revision == 0 {
            return Vec::new();
        }
        catalog
            .by_id
            .values()
            .filter(|r| of_unknown_revision(r))
            .map(|r| IndexDefinition::clone(&r.def))
            .collect()
    }

    /// Whether any active definition's commit is not known here, answered
    /// from a count kept as definitions are registered, without walking them.
    pub fn has_unknown_revision(&self) -> bool {
        self.indexes.read().unknown_revision > 0
    }

    /// Every active index (owned clones).
    pub fn all(&self) -> Vec<IndexDefinition> {
        self.defs_where(|_| true)
    }

    /// Whether any B-tree index on `label` reads `property`, as an indexed
    /// value or as its partial filter.
    pub fn reads_property(&self, label: &str, property: &str) -> bool {
        self.btree_for_label(label).iter().any(|r| {
            r.def.properties.iter().any(|p| p == property)
                || r.def
                    .filter
                    .as_ref()
                    .is_some_and(|f| f.property() == property)
        })
    }

    /// Check if any index exists for a label.
    pub fn has_indexes_for(&self, label: &str) -> bool {
        self.indexes
            .read()
            .by_id
            .values()
            .any(|r| r.def.label == label)
    }

    /// Whether any B-tree index, whose entries a write maintains, exists for
    /// a label. The check a write makes before any other index work.
    pub fn has_btree_for(&self, label: &str) -> bool {
        self.indexes
            .read()
            .by_id
            .values()
            .any(|r| r.def.label == label && r.def.index_type == IndexType::BTree)
    }

    /// Number of registered indexes.
    pub fn len(&self) -> usize {
        self.indexes.read().by_id.len()
    }

    /// Whether the registry is empty.
    pub fn is_empty(&self) -> bool {
        self.indexes.read().by_id.is_empty()
    }

    /// Stage the entries of a node of shard `shard_id` being created. A
    /// unique value another node holds refuses the write; each unique value
    /// claimed is appended to `claims`.
    pub fn on_node_created(
        &self,
        engine: &StorageEngine,
        txn: &mut Transaction,
        shard_id: u16,
        node: &NodeState<'_>,
        field_of: FieldOf<'_>,
        claims: &mut Vec<UniqueClaim>,
    ) -> Result<(), IndexWriteError> {
        for Registered {
            def: index,
            version,
            armed,
        } in self.btree_to_write(engine, node.label)?
        {
            let Some(values) = entry_values(&index, node.value_of) else {
                continue;
            };
            let Some(scope) = entry_scope(&index, node.carried) else {
                continue;
            };
            Self::bind(txn, &index, version)?;
            let staging = Staging {
                engine,
                shard_id,
                field_of,
                registry: Some((self, &*armed)),
            };
            stage_scoped(
                &staging,
                txn,
                &index,
                scope,
                node.carried,
                Owned::reading(node.owner(), node.value_of),
                None,
                Some(values),
                claims,
            )?;
        }
        Ok(())
    }

    /// Move the entries of a node whose property changes as `change`
    /// describes. Only the indexes that read the property are touched.
    pub fn on_property_changed(
        &self,
        engine: &StorageEngine,
        txn: &mut Transaction,
        shard_id: u16,
        change: &PropertyChange<'_>,
        field_of: FieldOf<'_>,
        claims: &mut Vec<UniqueClaim>,
    ) -> Result<(), IndexWriteError> {
        for Registered {
            def: index,
            version,
            armed,
        } in self.btree_to_write(engine, change.label)?
        {
            let changed = |p: &str| change.properties.contains(&p);
            let reads = index.properties.iter().any(|p| changed(p))
                || index.filter.as_ref().is_some_and(|f| changed(f.property()));
            if !reads {
                continue;
            }
            let old = entry_values(&index, change.before);
            let new = entry_values(&index, change.after);
            if old == new {
                continue;
            }
            let Some(scope) = entry_scope(&index, change.carried) else {
                continue;
            };
            Self::bind(txn, &index, version)?;
            let owner = EntryOwner {
                node_id: change.node_id.as_raw(),
                valid_from: change.valid_from,
            };
            let staging = Staging {
                engine,
                shard_id,
                field_of,
                registry: Some((self, &*armed)),
            };
            // An entry not yet moved to the scope it belongs in is cleared
            // where it stands.
            if let Some(old) = &old {
                clear_elsewhere(engine, txn, &index, scope, field_of, owner, old)?;
            }
            stage_scoped(
                &staging,
                txn,
                &index,
                scope,
                change.carried,
                Owned::reading(owner, change.after),
                old,
                new,
                claims,
            )?;
        }
        Ok(())
    }

    /// Claim again the unique values of a version of a temporal node whose
    /// valid time moved (its end corrected in place, or the version now a
    /// deletion) while its values stayed: they are decided anew over the
    /// valid time it now states, against every other owner as the attempt
    /// leaves them.
    pub fn on_version_span_changed(
        &self,
        engine: &StorageEngine,
        txn: &mut Transaction,
        shard_id: u16,
        node: &NodeState<'_>,
        field_of: FieldOf<'_>,
        claims: &mut Vec<UniqueClaim>,
    ) -> Result<(), IndexWriteError> {
        for Registered {
            def: index,
            version,
            armed,
        } in self.btree_to_write(engine, node.label)?
        {
            if !index.unique {
                continue;
            }
            let Some(values) = entry_values(&index, node.value_of) else {
                continue;
            };
            let Some(scope) = entry_scope(&index, node.carried) else {
                continue;
            };
            Self::bind(txn, &index, version)?;
            let staging = Staging {
                engine,
                shard_id,
                field_of,
                registry: Some((self, &*armed)),
            };
            let owned = Owned {
                reclaim: true,
                ..Owned::reading(node.owner(), node.value_of)
            };
            stage_scoped(
                &staging,
                txn,
                &index,
                scope,
                node.carried,
                owned,
                Some(values.clone()),
                Some(values),
                claims,
            )?;
        }
        Ok(())
    }

    /// Stage the removal of the entries of a node being deleted.
    pub fn on_node_deleted(
        &self,
        engine: &StorageEngine,
        txn: &mut Transaction,
        node: &NodeState<'_>,
        field_of: FieldOf<'_>,
    ) -> Result<(), StoreError> {
        let store = LocalIndexStore::new(engine);
        for Registered {
            def: index,
            version,
            ..
        } in self.btree_to_write(engine, node.label)?
        {
            if let Some(values) = entry_values(&index, node.value_of) {
                Self::bind(txn, &index, version)?;
                // The entry may stand in any scope of the label while a
                // change moves its carriers; a unique entry is released only
                // where the node holds it.
                for scope in index_scopes(&index) {
                    store.stage_membership(
                        txn,
                        &scoped(&index, scope),
                        field_of,
                        node.owner(),
                        Some(&values),
                        None,
                    )?;
                }
            }
        }
        Ok(())
    }
}

impl IndexRegistry {
    /// The namespace's label lookup (owned clone), with whether the use
    /// guard of this member's copy of its generation is stored in this run.
    pub fn label_lookup(&self) -> Option<(IndexDefinition, bool)> {
        let catalog = self.indexes.read();
        let registered = catalog.label_lookup()?;
        Some((
            IndexDefinition::clone(&registered.def),
            registered.armed.load(Ordering::Acquire),
        ))
    }

    /// Whether the namespace's label lookup is registered here and not
    /// failed, read in place under the catalog's guard.
    pub fn label_lookup_in_force(&self) -> bool {
        self.indexes
            .read()
            .label_lookup()
            .is_some_and(|registered| {
                !matches!(registered.def.state, super::IndexState::Failed { .. })
            })
    }

    /// [`Self::label_lookup`] with the version of its stored record as this
    /// member registered it: the commit that published it ready, so a
    /// snapshot before it may read a generation not filled yet. `None` for
    /// one registered without a stored record.
    pub fn label_lookup_published(&self) -> Option<(IndexDefinition, Option<u64>)> {
        let catalog = self.indexes.read();
        let registered = catalog.label_lookup()?;
        Some((IndexDefinition::clone(&registered.def), registered.version))
    }

    /// [`Self::label_lookup_published`] for a write, which binds to what it
    /// gets: a lookup a fold is committing is taken as stored.
    ///
    /// # Errors
    ///
    /// A storage failure reading the stored definition.
    pub fn label_lookup_to_write(
        &self,
        engine: &StorageEngine,
    ) -> Result<Option<(IndexDefinition, Option<u64>)>, StoreError> {
        let folding = {
            let catalog = self.indexes.read();
            let Some(registered) = catalog.label_lookup() else {
                return Ok(None);
            };
            if catalog.folding != Some(registered.def.id) {
                return Ok(Some((
                    IndexDefinition::clone(&registered.def),
                    registered.version,
                )));
            }
            registered.def.id
        };
        Ok(LocalIndexStore::new(engine)
            .definition_versioned(folding)?
            .map(|(def, version)| (def, Some(version))))
    }

    /// Stage node `node` of shard `shard` moving from the labels `before` to
    /// `after` in the namespace's label lookup `lookup` (as
    /// [`Self::label_lookup_to_write`] gave it, with the version of its
    /// record), bound to that definition: a building lookup is maintained as
    /// a ready one is, so its build misses no write, and a change of its
    /// selection before the commit refuses the write, to be retried under
    /// the selection in force. The memberships are judged under the same
    /// definition the caller read.
    ///
    /// # Errors
    ///
    /// A storage failure.
    #[allow(clippy::too_many_arguments)]
    pub fn on_labels_changed(
        &self,
        engine: &StorageEngine,
        txn: &mut Transaction,
        (def, version): (&IndexDefinition, Option<u64>),
        shard: u16,
        node: NodeId,
        before: coordinode_modality::LabelMembership<'_>,
        after: coordinode_modality::LabelMembership<'_>,
    ) -> Result<(), StoreError> {
        if matches!(def.state, super::IndexState::Failed { .. }) {
            return Ok(());
        }
        Self::bind(txn, def, version)?;
        LocalIndexStore::new(engine).stage_label_postings_txn(txn, def, shard, node, before, after)
    }

    /// Stage the postings node `node` of shard `shard` does not have yet for
    /// the labels `held`, bound to the label lookup `lookup` as
    /// [`Self::on_labels_changed`] is: a version of a temporal node, whose
    /// earlier versions keep their labels in its history.
    ///
    /// # Errors
    ///
    /// A storage failure.
    pub fn on_labels_held(
        &self,
        engine: &StorageEngine,
        txn: &mut Transaction,
        (def, version): (&IndexDefinition, Option<u64>),
        shard: u16,
        node: NodeId,
        held: coordinode_modality::LabelMembership<'_>,
    ) -> Result<(), StoreError> {
        if matches!(def.state, super::IndexState::Failed { .. }) {
            return Ok(());
        }
        Self::bind(txn, def, version)?;
        LocalIndexStore::new(engine).stage_label_presence_txn(txn, def, shard, node, held)
    }

    /// Bind the writing transaction's effects in `index` to the definition
    /// record this member read, when it read one: a transition, drop or
    /// rebuild of the index before the commit refuses the write, to be
    /// retried under the binding in force. The version is the commit that
    /// wrote the record, which it keeps for as long as it stands.
    fn bind(
        txn: &mut Transaction,
        index: &IndexDefinition,
        version: Option<u64>,
    ) -> Result<(), StoreError> {
        let Some(read) = version else {
            return Ok(());
        };
        txn.bind_index_condition(&index.schema_key(), Some(read))?;
        Ok(())
    }
}

/// Stage the entry `index` holds for `owner` (a node, or one version of a
/// temporal node, of shard `shard_id`) whose properties `value_of` answers,
/// if it has one there, and say whether it did. A unique value another node
/// holds refuses the write; a unique value claimed is appended to `claims`.
#[allow(clippy::too_many_arguments)]
pub fn stage_node_entry(
    engine: &StorageEngine,
    txn: &mut Transaction,
    shard_id: u16,
    index: &IndexDefinition,
    owner: EntryOwner,
    value_of: &dyn Fn(&str) -> Option<Value>,
    field_of: FieldOf<'_>,
    claims: &mut Vec<UniqueClaim>,
) -> Result<bool, IndexWriteError> {
    match entry_values(index, value_of) {
        Some(values) => stage(
            &Staging {
                engine,
                shard_id,
                field_of,
                registry: None,
            },
            txn,
            index,
            (index.generation, false),
            Owned::reading(owner, value_of),
            None,
            Some(values),
            claims,
        ),
        None => Ok(false),
    }
}

/// A property lookup over a stored node: declared properties through the
/// field dictionary, then the undeclared ones kept by name.
pub fn record_lookup<'r>(
    record: &'r coordinode_core::graph::node::NodeRecord,
    interner: &'r coordinode_core::graph::intern::FieldInterner,
) -> impl Fn(&str) -> Option<Value> + 'r {
    let lent = record_lending(record, interner);
    move |name| lent(name).cloned()
}

/// [`record_lookup`] of a reader that keeps no value: each is lent where the
/// record holds it.
pub(crate) fn record_lending<'r>(
    record: &'r coordinode_core::graph::node::NodeRecord,
    interner: &'r coordinode_core::graph::intern::FieldInterner,
) -> impl Fn(&str) -> Option<&'r Value> + 'r {
    move |name| {
        interner
            .lookup(name)
            .and_then(|field| record.get(field))
            .or_else(|| record.get_extra(name))
    }
}

/// What staging an entry reads besides the entry: the store, the shard its
/// nodes live in, the field dictionary, and the registry that keeps which
/// generations are suspect with the definition's armed flag (`None` for a
/// build filling a generation no reader uses yet).
struct Staging<'a> {
    engine: &'a StorageEngine,
    shard_id: u16,
    field_of: FieldOf<'a>,
    registry: Option<(&'a IndexRegistry, &'a AtomicBool)>,
}

/// The key scopes an entry of `index` may stand in: its own generation, and
/// each part a change of what a type implies keeps apart for its label.
fn index_scopes(index: &IndexDefinition) -> smallvec::SmallVec<[GenerationId; 2]> {
    match index.selection.first() {
        None => smallvec::smallvec![index.generation],
        Some(part) => index.scopes_of(part.label),
    }
}

/// Where `index` keeps the entry of a node carrying its label as `carried`
/// says; `None` when it keeps none.
fn entry_scope(index: &IndexDefinition, carried: Carried) -> Option<GenerationId> {
    match index.selection.first() {
        None => carried.in_force.then_some(index.generation),
        Some(part) => index.placement(part.label, carried.in_force, carried.candidate),
    }
}

/// `index` with its entries keyed under `scope`: itself when that is its own
/// generation, so the steady state copies no definition.
fn scoped(index: &IndexDefinition, scope: GenerationId) -> std::borrow::Cow<'_, IndexDefinition> {
    if scope == index.generation {
        std::borrow::Cow::Borrowed(index)
    } else {
        std::borrow::Cow::Owned(index.in_scope(scope))
    }
}

/// Clear the entry `owner` holds for `old` in every scope of `index` but
/// `keep`: an entry a change moved, or has yet to move, stands in one of
/// them. Nothing for an index without parts.
fn clear_elsewhere(
    engine: &StorageEngine,
    txn: &mut Transaction,
    index: &IndexDefinition,
    keep: GenerationId,
    field_of: FieldOf<'_>,
    owner: EntryOwner,
    old: &[Value],
) -> Result<(), StoreError> {
    if index.selection.is_empty() {
        return Ok(());
    }
    let store = LocalIndexStore::new(engine);
    for scope in index_scopes(index).into_iter().filter(|s| *s != keep) {
        store.stage_membership(
            txn,
            &index.in_scope(scope),
            field_of,
            owner,
            Some(old),
            None,
        )?;
    }
    Ok(())
}

/// Place the entry `owner` (a node of shard `shard_id`, or one version of a
/// temporal one) holds in `index` where a node carrying its label as
/// `carried` says belongs: cleared from every other scope, put in that one,
/// holding a unique value to each interpretation the node carries the label
/// under. Idempotent. What reconciling a change of what a type implies does
/// for each stored node it moves, and what a build does for each node it
/// reads while such a change stands. Says whether an entry was staged.
///
/// # Errors
///
/// A unique value another node holds under one of those interpretations, or
/// a storage failure.
#[allow(clippy::too_many_arguments)]
pub(crate) fn place_entry(
    engine: &StorageEngine,
    txn: &mut Transaction,
    shard_id: u16,
    index: &IndexDefinition,
    carried: Carried,
    owner: EntryOwner,
    value_of: &dyn Fn(&str) -> Option<Value>,
    field_of: FieldOf<'_>,
) -> Result<bool, IndexWriteError> {
    let Some(values) = entry_values(index, value_of) else {
        return Ok(false);
    };
    let scope = entry_scope(index, carried);
    let store = LocalIndexStore::new(engine);
    for other in index_scopes(index)
        .into_iter()
        .filter(|s| Some(*s) != scope)
    {
        store.stage_membership(
            txn,
            &scoped(index, other),
            field_of,
            owner,
            Some(&values),
            None,
        )?;
    }
    let Some(scope) = scope else {
        return Ok(false);
    };
    stage_scoped(
        &Staging {
            engine,
            shard_id,
            field_of,
            registry: None,
        },
        txn,
        index,
        scope,
        carried,
        Owned::reading(owner, value_of),
        None,
        Some(values),
        &mut Vec::new(),
    )
}

/// [`stage`] of `owner`'s entry in `index` under `scope`, holding a unique
/// value to every interpretation the node carries the label under: the
/// value is refused when a node holding it stands in another scope one of
/// them reads.
#[allow(clippy::too_many_arguments)]
fn stage_scoped(
    staging: &Staging<'_>,
    txn: &mut Transaction,
    index: &IndexDefinition,
    scope: GenerationId,
    carried: Carried,
    owned: Owned,
    old: Option<Vec<Value>>,
    new: Option<Vec<Value>>,
    claims: &mut Vec<UniqueClaim>,
) -> Result<bool, IndexWriteError> {
    use coordinode_modality::Interpretation;
    let Owned { owner, during, .. } = owned;
    if index.unique
        && let (Some(part), Some(values), Some(during)) = (index.selection.first(), &new, during)
    {
        let node_id = NodeId::from_raw(owner.node_id);
        let budget = coordinode_modality::index::WriteBudget::of(txn);
        let mut held = budget.get().empty_charge();
        let tuples = coordinode_modality::index::charged_tuples(values, &mut held)?;
        // The scopes read below are read at this attempt's view: a holder
        // another attempt commits in one of them meanwhile is not seen
        // there, and its entry key is not this one's. Both advance the
        // value's ownership revision as they stage it, so one of them is
        // refused at its commit.
        let mut views: smallvec::SmallVec<[(GenerationId, bool); 4]> = smallvec::SmallVec::new();
        if carried.in_force {
            views.extend(
                index
                    .eligible_scopes(part.label, Interpretation::InForce)
                    .into_iter()
                    .map(|s| (s, false)),
            );
        }
        if carried.candidate
            && let Some(operation) = index.proposed_operation(part.label)
        {
            views.extend(
                index
                    .eligible_scopes(part.label, Interpretation::Candidate(operation))
                    .into_iter()
                    .map(|s| (s, true)),
            );
        }
        for (other, candidate) in views.into_iter().filter(|(s, _)| *s != scope) {
            let other = scoped(index, other);
            let mut found = held.empty_like();
            let mut owners = other_owners(txn, &other, &tuples, node_id, &mut found)?;
            owners.dedup_by_key(|(owner, _)| *owner);
            for (holder, _) in owners {
                let backing = held_over(
                    staging.engine,
                    txn,
                    staging.shard_id,
                    &other,
                    staging.field_of,
                    holder,
                    (&tuples, candidate),
                )?;
                if matches!(backing, Backing::Over(over) if over.overlaps(&during)) {
                    let holder = NodeId::from_raw(holder.node_id);
                    return Err(UniqueViolation::new(index, values, holder).into());
                }
            }
        }
    }
    let target = scoped(index, scope);
    // A holder found in the gained part carries the label under the
    // candidate only.
    let candidate = index
        .selection
        .iter()
        .any(|p| p.part == scope && p.role == coordinode_modality::PartRole::Gained);
    stage(
        staging,
        txn,
        &target,
        (index.generation, candidate),
        owned,
        old,
        new,
        claims,
    )
}

/// Who an entry is staged for: its owner, the valid time the owner holds
/// the entry's values over (`None` for a version that is a deletion, which
/// holds nothing), and whether its unique values are claimed again even
/// when its entry stays as it is, as when that valid time moved.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Owned {
    pub(crate) owner: EntryOwner,
    pub(crate) during: Option<ValidSpan>,
    pub(crate) reclaim: bool,
}

impl Owned {
    /// `owner` holding the values `value_of` reads, over the valid time its
    /// record states.
    pub(crate) fn reading(owner: EntryOwner, value_of: &dyn Fn(&str) -> Option<Value>) -> Self {
        Self {
            owner,
            during: owner_span(owner, value_of),
            reclaim: false,
        }
    }
}

/// Stage `owner`'s membership in `index` moving from `old` to `new`,
/// refusing a unique value another node holds, and say whether an entry was
/// put.
///
/// A unique entry names the value's holder, and the holder is checked
/// against its own record before the value is refused: an entry naming a
/// node that does not hold the value is wrong. That marks the generation
/// suspect and leaves the value to be proved free from the stored nodes
/// when the statement commits; a wrong entry is never taken as proof that
/// the value is free, nor as a duplicate of the node it names.
#[allow(clippy::too_many_arguments)]
fn stage(
    staging: &Staging<'_>,
    txn: &mut Transaction,
    index: &IndexDefinition,
    (serving, candidate): (GenerationId, bool),
    Owned {
        owner,
        during,
        reclaim,
    }: Owned,
    old: Option<Vec<Value>>,
    new: Option<Vec<Value>>,
    claims: &mut Vec<UniqueClaim>,
) -> Result<bool, IndexWriteError> {
    let node_id = NodeId::from_raw(owner.node_id);
    let store = LocalIndexStore::new(staging.engine);
    let mut needs_source_proof = false;
    if index.unique
        && let Some(values) = &new
        && let Some(during) = during
    {
        // The entries prove a value free only from a copy armed for use
        // and not suspect: the copy of the generation the index serves, its
        // parts included. A holder they name is checked against its own
        // record either way, so it is positive evidence from any copy.
        needs_source_proof = staging.registry.is_some_and(|(r, armed)| {
            !r.use_copy(staging.engine, serving, armed) || r.is_suspect(serving)
        });
        // Every other owner, not only the first: one whose entry turned out
        // stale must not hide a real holder behind it.
        let budget = coordinode_modality::index::WriteBudget::of(txn);
        let mut others = budget.get().empty_charge();
        let tuples = coordinode_modality::index::charged_tuples(values, &mut others)?;
        let owners = other_owners(txn, index, &tuples, node_id, &mut others)?;
        for entries in owners.chunk_by(|one, other| one.0 == other.0) {
            let holder = entries[0].0;
            let backing = held_over(
                staging.engine,
                txn,
                staging.shard_id,
                index,
                staging.field_of,
                holder,
                (&tuples, candidate),
            )?;
            if backing != Backing::Missing {
                // A version of a temporal node is decided at the commit, over
                // the valid time every owner states as the attempt leaves it:
                // an owner the attempt ends later, in the same transaction,
                // is not one here.
                if during == ValidSpan::ALWAYS && matches!(backing, Backing::Over(_)) {
                    let holder = NodeId::from_raw(holder.node_id);
                    return Err(UniqueViolation::new(index, values, holder).into());
                }
                continue;
            }
            if let Some((registry, _)) = staging.registry {
                for &(_, at) in entries {
                    let _copied = budget
                        .get()
                        .reserve(tuples[at].len() as u64)
                        .map_err(StoreError::Budget)?;
                    let stale = Mismatch::Extra {
                        node: holder.node_id,
                        valid_from: holder.valid_from,
                        tuple: tuples[at].clone(),
                    };
                    registry.report_mismatch(staging.engine, index, stale);
                }
            }
            needs_source_proof = true;
        }
    }
    let written = store.stage_membership(
        txn,
        index,
        staging.field_of,
        owner,
        old.as_deref(),
        new.as_deref(),
    )? > 0;
    if index.unique
        && (written || reclaim)
        && let Some(values) = new
    {
        claims.push(UniqueClaim {
            index: index.clone(),
            values,
            node_id,
            needs_source_proof,
        });
    }
    Ok(written)
}

/// The owners other than the node `node_id` with an entry under one of
/// `tuples` in `index`, as `txn` sees them, each with the place of its tuple;
/// the entries of one owner follow one another. The entries are streamed, not
/// copied; each growth of the list returned is charged to `kept`, which the
/// caller keeps as long as the list.
fn other_owners(
    txn: &Transaction,
    index: &IndexDefinition,
    tuples: &[Vec<u8>],
    node_id: NodeId,
    kept: &mut MemoryCharge<'_>,
) -> Result<Vec<(EntryOwner, usize)>, StoreError> {
    use coordinode_core::index::encoding::{
        decode_entry, entry_value_prefix, entry_value_prefix_bytes,
    };
    let budget = coordinode_modality::index::WriteBudget::of(txn);
    let mut out: Vec<(EntryOwner, usize)> = Vec::new();
    for (at, tuple) in tuples.iter().enumerate() {
        // The value's prefix, and the copies the scan makes of it: where the
        // transaction's own entries begin, the stored form and the two ends
        // of its range.
        let prefix = entry_value_prefix_bytes(tuple) as u64;
        let _scanning = budget.get().reserve(5 * prefix)?;
        txn.prefix_for_each(
            coordinode_storage::engine::partition::Partition::Idx,
            &entry_value_prefix(index.generation, tuple),
            budget.get(),
            |key, _| -> Result<(), StoreError> {
                if let Some((node, valid_from)) = decode_entry(index.generation, key)
                    && node != node_id.as_raw()
                {
                    let owner = EntryOwner {
                        node_id: node,
                        valid_from,
                    };
                    push_charged(&mut out, (owner, at), kept)?;
                }
                Ok(())
            },
        )?;
    }
    out.sort_unstable_by_key(|(owner, at)| (owner.node_id, owner.valid_from, *at));
    Ok(out)
}

/// What an owner's record says of an entry naming it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Backing {
    /// The owner is gone or does not hold the value: the entry is wrong.
    Missing,
    /// The record of a deletion carries the value: the entry belongs to it,
    /// and it holds the value at no instant.
    Never,
    /// The owner holds the value over this time.
    Over(ValidSpan),
}

/// The valid time over which `owner`, a node of shard `shard_id` or one
/// version of a temporal one, holds one of the entries `tuples` in `index`,
/// as `txn` sees its record. Checked
/// against the index's own interpretation (its label, sparse and partial
/// rules, each list element), not against any query, with the label judged
/// under the candidates published (`candidate`) instead of the facts in
/// force: what an entry found in a part only the candidate reads is checked
/// against. Of the record only what decides that is read, and paid for by the
/// write budget of `txn` while it is compared.
///
/// # Errors
///
/// A storage failure, the budget's refusal or an undecodable record.
pub(crate) fn held_over(
    engine: &StorageEngine,
    txn: &Transaction,
    shard_id: u16,
    index: &IndexDefinition,
    field_of: FieldOf<'_>,
    owner: EntryOwner,
    (tuples, candidate): (&[Vec<u8>], bool),
) -> Result<Backing, StoreError> {
    use crate::index::membership::CatalogMembership;
    use coordinode_core::graph::node::{VersionBounds, node_write_key};
    let budget = coordinode_modality::index::WriteBudget::of(txn);
    let mut held = budget.get().empty_charge();
    let bounding = owner.valid_from.map_or((None, None), |_| {
        (field_of("valid_to"), field_of("__deleted__"))
    });
    // The indexed properties, the filter's and the two bounds.
    let wanted = index.properties.len() + 3;
    held.grow(
        (wanted * (core::mem::size_of::<&str>() + core::mem::size_of::<u32>())
            + index.interpretation_bytes()) as u64,
    )?;
    let mut names: Vec<&str> = Vec::with_capacity(wanted);
    names.extend(index.properties.iter().map(String::as_str));
    names.extend(index.filter.as_ref().map(|f| f.property()));
    let mut fields: Vec<u32> = Vec::with_capacity(wanted);
    fields.extend(names.iter().filter_map(|name| field_of(name)));
    fields.extend([bounding.0, bounding.1].into_iter().flatten());

    let key = node_write_key(shard_id, NodeId::from_raw(owner.node_id), owner.valid_from);
    let read = coordinode_modality::LocalNodeStore::project_charged(
        txn,
        &key,
        (&fields, &names),
        &mut held,
    )?;
    let Some(record) = read else {
        return Ok(Backing::Missing);
    };
    // The owner's labels are judged under the catalog of the view its
    // record is read at: a catalog read anywhere else may miss a change of
    // what a type implies that the record's view holds, or hold one it
    // does not. A transaction straight on the engine reads the latest.
    let mut membership = match (txn.snapshot(), candidate) {
        (Some(at), true) => CatalogMembership::candidates_at(engine, at),
        (Some(at), false) => CatalogMembership::at(engine, at),
        (None, true) => CatalogMembership::candidates(engine),
        (None, false) => CatalogMembership::current(engine),
    };
    if !membership.carries_named(&record, &index.label)? {
        return Ok(Backing::Missing);
    }
    // The values compared are copies of the record's.
    held.grow(record.held_bytes())?;
    let Some(values) = index.interpretation(field_of).record_membership(&record) else {
        return Ok(Backing::Missing);
    };
    let holds = coordinode_modality::index::charged_tuples(&values, &mut held)?
        .iter()
        .any(|tuple| tuples.contains(tuple));
    if !holds {
        return Ok(Backing::Missing);
    }
    let over = match owner.valid_from {
        None => Some(ValidSpan::ALWAYS),
        Some(valid_from) => ValidSpan::of_version(
            valid_from,
            VersionBounds::of(&record, bounding.0, bounding.1),
        ),
    };
    Ok(over.map_or(Backing::Never, Backing::Over))
}

/// The valid time over which `owner` holds the values `value_of` reads: an
/// ordinary node at every instant, a version of a temporal node from its
/// start up to its `valid_to`; `None` for a version that is a deletion,
/// which holds nothing.
pub(crate) fn owner_span(
    owner: EntryOwner,
    value_of: &dyn Fn(&str) -> Option<Value>,
) -> Option<ValidSpan> {
    let Some(valid_from) = owner.valid_from else {
        return Some(ValidSpan::ALWAYS);
    };
    if matches!(value_of("__deleted__"), Some(Value::Bool(true))) {
        return None;
    }
    Some(ValidSpan {
        from: Some(valid_from),
        to: match value_of("valid_to") {
            Some(Value::Int(t) | Value::Timestamp(t)) => Some(t),
            _ => None,
        },
    })
}

impl Default for IndexRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
