//! Durable background index builds.
//!
//! A CREATE or a rebuild admits its build with the publication of the index:
//! an [`IndexBuildRecord`] committed in the same catalog commit as the
//! definition. From then on the build belongs to the engine, not to the
//! request that asked for it: an executor thread of [`IndexBuildService`]
//! takes it, fills the generation and publishes the outcome, and a caller
//! only waits for that outcome. A waiter that gives up cancels nothing.
//!
//! Every move of a build (taken, published, failed, cancelled) is a catalog
//! commit conditioned on the record the mover read. A mover whose commit
//! meets another reads the record again and retries while the move is still
//! its own to make, so publication, failure and cancellation cannot all
//! land, and none is lost to a transient conflict. An executor that lost its
//! build (a cancellation, a drop, another executor after a leader change)
//! cannot finish it, and its waiters follow the record to the outcome the
//! winner reaches. The pages of a backfill are bound to the definition
//! record, which a cancellation or a drop moves in the same commit, so a
//! fenced executor writes no further entry either.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use coordinode_core::budget::{MemoryCharge, QueryBudget};
use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::txn::proposal::{ProposalIdGenerator, ProposalPipeline};
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_core::wait::{Changes, wait_past};
use coordinode_modality::{
    BuildFailure, BuildState, IndexBuildRecord, IndexStore as _, LocalIndexStore, StoreError,
    takes_first_dimension,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::transaction::{CommitError, Transaction};
use rustc_hash::FxHashMap;

use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::Value;
use coordinode_modality::DuplicateRepair;

use super::build::{Backfill, BackfillError, BackfillProgress, DuplicateRepairer};
use super::definition::{GenerationId, IndexDefinition, IndexState};
use super::registry::{IndexRegistry, UniqueViolation};
use super::text_registry::TextIndexRegistry;

/// A build a member runs for itself: an index whose structure every member
/// derives from the data it holds (a full-text index), so the build has no
/// catalog moves and its readiness is the member's own. Returns how many
/// records it indexed.
pub type LocalBuild = Box<dyn FnOnce(&dyn BuildEnvironment) -> Result<u64, BuildError> + Send>;

/// What a build executor needs from the deployment that runs it: the store,
/// the field dictionary, the registry writers consult, and the commit path
/// every write of the build goes through, so pages and catalog moves
/// replicate like any other write.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot run index builds",
    label = "a build environment is required here",
    note = "an embedded database provides one over its engine, log and field dictionary"
)]
pub trait BuildEnvironment: Send + Sync {
    /// The storage engine the index lives in.
    fn engine(&self) -> &StorageEngine;

    /// The timestamp oracle; `None` for a direct-mode engine.
    fn oracle(&self) -> Option<&TimestampOracle>;

    /// The field dictionary as it stands now.
    ///
    /// # Errors
    ///
    /// The dictionary could not be read.
    fn fields(&self) -> Result<FieldInterner, String>;

    /// The shard whose nodes are indexed.
    fn shard_id(&self) -> u16;

    /// The registry writers maintain indexes through.
    fn registry(&self) -> &IndexRegistry;

    /// The full-text indexes this member keeps, `None` where it keeps none.
    fn text_registry(&self) -> Option<&TextIndexRegistry>;

    /// The vector indexes this member keeps, `None` where it keeps none.
    fn vector_registry(&self) -> Option<&crate::index::VectorIndexRegistry>;

    /// Commit one backfill page through the deployment's write path.
    ///
    /// # Errors
    ///
    /// The commit failed; a conflict is read again by the backfill.
    fn commit_page(&self, txn: &mut Transaction<'_>) -> Result<(), CommitError>;

    /// Commit one catalog move of a build through the deployment's write
    /// path.
    ///
    /// # Errors
    ///
    /// The commit failed; a conflict means another move met this one.
    fn commit_catalog(&self, txn: &mut Transaction<'_>) -> Result<(), CommitError>;

    /// The log a statement the build runs commits through (a duplicate
    /// repair), with the proposal ids it takes; `None` for a member whose
    /// commits apply to its engine directly.
    fn statement_log(&self) -> Option<(&dyn ProposalPipeline, &ProposalIdGenerator)>;
}

/// Why provisioning the namespace's label lookup for a catalog change left
/// none in the catalog.
#[derive(Debug)]
pub enum LookupProvisioningError {
    /// Its commit was refused, and no other writer's lookup is in force: the
    /// refusal as the commit gave it.
    Refused(CommitError),
    /// The catalog could not be read or written, or the build could not
    /// start.
    Failed(String),
}

impl From<String> for LookupProvisioningError {
    fn from(reason: String) -> Self {
        Self::Failed(reason)
    }
}

/// Why a build did not publish its index.
#[derive(Debug, Clone, thiserror::Error)]
pub enum BuildError {
    /// The stored data holds a value of the unique index twice.
    #[error(transparent)]
    Duplicate(UniqueViolation),
    /// The stored data holds values the index cannot hold: an entry key
    /// longer than a key may be, or lists making too many entries.
    #[error(transparent)]
    IndexEntry(coordinode_core::index::derive::EntryError),
    /// A page of the work did not fit the memory a page may take, even one
    /// node or entry at a time.
    #[error("index maintenance needs more memory than a page may take: {0}")]
    Budget(coordinode_core::budget::BudgetStop),
    /// Any other failure, as the build record keeps it.
    #[error("{0}")]
    Other(String),
}

impl BuildError {
    /// The refusal the record keeps typed, when this is one.
    pub fn cause(&self) -> Option<coordinode_modality::FailureCause> {
        use coordinode_modality::FailureCause;
        match self {
            Self::IndexEntry(entry) => Some(FailureCause::IndexEntry(*entry)),
            Self::Budget(stop) => Some(FailureCause::Budget(*stop)),
            _ => None,
        }
    }

    /// The typed refusal `cause` names, or `reason` as it was recorded.
    pub fn of(cause: Option<coordinode_modality::FailureCause>, reason: String) -> Self {
        use coordinode_modality::FailureCause;
        match cause {
            Some(FailureCause::IndexEntry(entry)) => Self::IndexEntry(entry),
            Some(FailureCause::Budget(stop)) => Self::Budget(stop),
            None => Self::Other(reason),
        }
    }
}

/// The outcome of a build, as a waiter receives it.
#[derive(Debug, Clone)]
pub enum IndexBuildOutcome {
    /// The index was published ready.
    Published {
        /// Nodes indexed, `None` when the outcome was read back from the
        /// catalog rather than from the executor that published it.
        indexed: Option<u64>,
    },
    /// The build failed; per its record the index was withdrawn or kept
    /// failed.
    Failed(BuildError),
    /// The build was cancelled, or its index dropped, before it finished.
    Cancelled,
}

/// Where an executor of this process stands with one build.
enum Slot {
    /// An executor thread has it.
    Running {
        /// A build this member runs for itself, which no record tells of.
        local: bool,
    },
    /// The executor reached this outcome.
    Done(IndexBuildOutcome),
    /// The executor lost the build to another one (after a leader change),
    /// whose outcome the record will carry.
    Lost,
}

/// How an executor's attempt at a build ended.
enum Executed {
    /// The build has this outcome.
    Outcome(IndexBuildOutcome),
    /// Another executor holds the build; the record will say how it ends.
    Lost,
}

impl Executed {
    /// How `work` ended, a panic of it being the failure of the build.
    fn caught(work: impl FnOnce() -> Self) -> Self {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|panic| {
            Self::Outcome(IndexBuildOutcome::Failed(BuildError::Other(panic_message(
                &*panic,
            ))))
        })
    }
}

/// How the final move of an executor's build went.
enum Concluded {
    /// The move landed on this definition as it stood, its parts kept: the
    /// definition read for the move, handed over whole rather than cloned,
    /// boxed so the other outcomes stay small.
    Landed(Box<IndexDefinition>),
    /// Another mover ended the build first, with this outcome.
    Ended(IndexBuildOutcome),
    /// Another executor took the build over.
    Lost,
    /// The record still names this executor, but the definition is no
    /// longer the one taken with at most its parts changed (dropped, rebuilt
    /// into another generation, or redescribed): the executor settles its
    /// record for that instead.
    Moved,
}

/// A failed build as its executor told the catalog.
struct Failure {
    error: BuildError,
    /// What the record leaves of the index.
    on_failure: BuildFailure,
    /// How the move went; the error of one the catalog did not take, which
    /// leaves the index and the record as they were.
    concluded: Result<Concluded, String>,
}

struct Shared {
    env: Arc<dyn BuildEnvironment>,
    /// Retunable while builds run: a seat and a backfill read it when they
    /// start.
    config: parking_lot::RwLock<IndexBuildConfig>,
    slots: parking_lot::Mutex<FxHashMap<GenerationId, Slot>>,
    /// Moves once a slot of an executor that ended says how.
    finished: Changes,
    /// Builds executing now, bounded by `config.max_running`.
    running: parking_lot::Mutex<usize>,
    vacancy: parking_lot::Condvar,
    /// Where each build an executor of this process holds stands now.
    phases: parking_lot::Mutex<FxHashMap<GenerationId, BuildPhase>>,
    /// The last node key each backfill of this process committed entries
    /// through. Kept in memory: a build no executor here holds is taken as
    /// covering nothing, which only makes a write read more.
    covered: parking_lot::Mutex<FxHashMap<GenerationId, Vec<u8>>>,
    /// Set by [`IndexBuildService::shutdown`]: executors stop between pages
    /// and no new one starts.
    stopping: core::sync::atomic::AtomicBool,
    /// The executor threads started here, joined at shutdown so none
    /// outlives the storage it holds.
    executors: parking_lot::Mutex<Vec<std::thread::JoinHandle<()>>>,
    /// The folds of the parts concluded changes left, asked for and done.
    folding: folding::FoldRequests,
    /// Where an executor of this process stands with each check it holds.
    checks: parking_lot::Mutex<FxHashMap<GenerationId, integrity::CheckSlot>>,
    /// Moves once `checks` says how a check here ended.
    check_done: Changes,
    /// When this process last asked for the periodic check of every index.
    last_sweep: parking_lot::Mutex<Option<Instant>>,
    /// Checks waiting for the next shared pass, which reads the records once
    /// for all of them.
    check_queue: parking_lot::Mutex<integrity::CheckQueue>,
    /// Generations whose copy on this member a local check reads now.
    local_checks: parking_lot::Mutex<rustc_hash::FxHashSet<GenerationId>>,
    /// Local checks waiting for the next pass over this member's copies.
    local_queue: parking_lot::Mutex<integrity::CheckQueue>,
    /// Where a replacement of a copy of this member is filled from, when
    /// the member has peers to fill it from.
    copy_source: parking_lot::RwLock<Option<Arc<dyn IndexCopySource>>>,
}

mod certify;
mod folding;
mod integrity;
mod vector;
pub use integrity::{CheckOutcome, CheckRequestError, CheckStatus};

/// A step a test runs once a certification has proved its candidates and
/// before it places or concludes anything: the window writes admitted under
/// the candidate after the proof land in.
#[cfg(any(test, feature = "test-hooks"))]
pub type ProofHook = Box<dyn FnOnce() + Send>;

/// The step [`ProofHook`] names, taken by the next certification.
#[cfg(any(test, feature = "test-hooks"))]
pub static AFTER_PROOF: parking_lot::Mutex<Option<ProofHook>> = parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn after_proof() {
    let hook = AFTER_PROOF.lock().take();
    if let Some(hook) = hook {
        hook();
    }
}

/// The step a test runs once the search indexes are prepared for a change and
/// before it is decided whether it comes into force, taken by the next one
/// they are prepared for: the window a write of the facts in force lands in.
#[cfg(any(test, feature = "test-hooks"))]
pub static AFTER_PREPARED: parking_lot::Mutex<Option<ProofHook>> = parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn after_prepared() {
    let hook = AFTER_PREPARED.lock().take();
    if let Some(hook) = hook {
        hook();
    }
}

/// Set by a test to stop the next certification once it has proved its
/// candidates, before it places or concludes anything, as a close there
/// stops it: its record stays without an outcome for the next open to take.
#[cfg(any(test, feature = "test-hooks"))]
pub static STOP_AFTER_PROOF: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Whether the certification that has just proved its candidates stops
/// there; never in a build without test hooks.
#[cfg(any(test, feature = "test-hooks"))]
fn stops_after_proof() -> bool {
    STOP_AFTER_PROOF.swap(false, core::sync::atomic::Ordering::AcqRel)
}

/// While a test sets it, no thread can be started for a build, as in a
/// process at its limit of them.
#[cfg(any(test, feature = "test-hooks"))]
pub static REFUSE_EXECUTORS: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

#[cfg(any(test, feature = "test-hooks"))]
fn refuses_executor() -> bool {
    REFUSE_EXECUTORS.load(core::sync::atomic::Ordering::Acquire)
}

/// The step a test runs once a certification executor has ended its run,
/// whatever it concluded, taken by the next one to end: what a test ordering
/// a resumed executor before another change installs.
#[cfg(any(test, feature = "test-hooks"))]
pub static AFTER_CERTIFICATION: parking_lot::Mutex<Option<ProofHook>> =
    parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn after_certification() {
    let hook = AFTER_CERTIFICATION.lock().take();
    if let Some(hook) = hook {
        hook();
    }
}

/// The step a test runs when a waiter for a fold parks, taken by the next one
/// to: it runs under the lock the fold's progress is told through, so what the
/// test does once told finds the waiter waiting.
#[cfg(any(test, feature = "test-hooks"))]
pub static ON_FOLD_WAIT: parking_lot::Mutex<Option<ProofHook>> = parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn on_fold_wait() {
    let hook = ON_FOLD_WAIT.lock().take();
    if let Some(hook) = hook {
        hook();
    }
}

/// The step a test runs when a waiter for an operation this service runs
/// is about to park, taken by the next one to: past the mark its wait starts
/// from, so what the test does once told ends that wait.
#[cfg(any(test, feature = "test-hooks"))]
pub static ON_OPERATION_WAIT: parking_lot::Mutex<Option<ProofHook>> = parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn on_operation_wait() {
    let hook = ON_OPERATION_WAIT.lock().take();
    if let Some(hook) = hook {
        hook();
    }
}

/// What a test runs once a count of a label has read what a change put in
/// force left pending for it, and before it reads the label's counter, taken
/// by the next count to get there.
#[cfg(any(test, feature = "test-hooks"))]
pub static AFTER_PENDING_COUNT: parking_lot::Mutex<Option<ProofHook>> =
    parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
pub(crate) fn after_pending_count() {
    let hook = AFTER_PENDING_COUNT.lock().take();
    if let Some(hook) = hook {
        hook();
    }
}

/// A step run after each committed step of a fold, told whether the step
/// emptied a part; returning `true` stops the fold there, as closing the
/// process does. What a test interrupting a fold at an exact step installs.
#[cfg(any(test, feature = "test-hooks"))]
pub type FoldHook = Box<dyn FnMut(bool) -> bool + Send>;

/// The step [`FoldHook`] names, run by every fold until taken out.
#[cfg(any(test, feature = "test-hooks"))]
pub static AFTER_FOLD_STEP: parking_lot::Mutex<Option<FoldHook>> = parking_lot::Mutex::new(None);

/// Whether the fold stops after a step that emptied a part (`emptied`) or
/// not; never in a build without test hooks.
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) fn fold_stops_after(emptied: bool) -> bool {
    AFTER_FOLD_STEP
        .lock()
        .as_mut()
        .is_some_and(|hook| hook(emptied))
}

/// Fills the replacement of one of this member's index copies from a peer's
/// copy of the same generation: registers it beside the published copy,
/// imports the peer's history of the generation, and records it complete.
/// The caller guards, publishes and verifies it.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot fill a replacement of an index copy",
    label = "not an index copy source",
    note = "a server provides one over its segment transfer to its peers"
)]
pub trait IndexCopySource: Send + Sync {
    /// Prepare the replacement of this member's copy of `generation`, ready
    /// to publish; on failure no replacement is left in preparation. Returns
    /// the proof the sending peer kept of its copy when the history carried
    /// one (see [`crate::index::transfer::import_proves`]).
    ///
    /// # Errors
    ///
    /// No peer could serve the generation's history, or it could not be
    /// imported.
    fn prepare(&self, generation: GenerationId) -> Result<Option<Vec<u8>>, String>;
}

/// How the engine runs its index builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexBuildConfig {
    /// Builds filling indexes at once (at least one); the others wait for a
    /// seat with their builds accepted.
    pub max_running: usize,
    /// How long a key-shaped backfill waits for the transactions opened
    /// before its index existed to end; a build that outwaits it fails. Also
    /// how long the cancellation of a change of what a type implies waits for
    /// what it kept apart in the indexes to be folded back.
    pub older_transactions_wait: Duration,
    /// The most stored node rows a write reads to prove a value it takes in
    /// a unique index still being built free; past it the write is refused
    /// as unresolved, to be retried once the build is done.
    pub unique_admission_read_limit: u64,
    /// How long a statement that creates an index waits for its build when
    /// it names no bound of its own. A statement that outwaits it returns
    /// with the build still running and the operation that identifies it;
    /// the build goes on without the statement.
    pub statement_wait: Duration,
    /// The most repairs one commit of a check writes.
    pub check_repair_batch: usize,
    /// Bytes of expected entries a check pass holds in memory before it
    /// spills sorted runs to scratch files under the data directory.
    pub check_memory: usize,
    /// The most disagreements a check repairs entry by entry; past it the
    /// damage is wide and the index is rebuilt into a fresh generation.
    pub check_max_repairs: u64,
    /// How often every B-tree index is checked against its records even
    /// when nothing reported it wrong; `None` checks only on reports and
    /// requests.
    pub check_interval: Option<Duration>,
    /// Stored node rows one commit of a change of what a type implies
    /// places in the indexes, while the change is proved.
    pub reconcile_page: usize,
    /// Index entries one commit moves back into an index's own entries
    /// once such a change concluded, each part of the change it drops from
    /// the index counted as one more.
    pub fold_page: usize,
    /// Bytes one commit of placement or folding may hold: the writes it
    /// stages and the rows it reads. A page that does not fit is halved and
    /// tried again; one node or entry that alone does not fit stops the work
    /// with a refusal, and nothing of it is committed.
    pub maintenance_page_bytes: u64,
}

/// Bytes one placement or fold commit may hold by default.
pub const DEFAULT_MAINTENANCE_PAGE_BYTES: u64 = 64 * 1024 * 1024;

/// Stored node rows one placement commit of an implication change reads
/// by default.
pub const DEFAULT_RECONCILE_PAGE: usize = 512;

/// Index entries one fold commit moves, and parts it drops, by default.
pub const DEFAULT_FOLD_PAGE: usize = 512;

/// The most stored node rows a write reads by default to prove a value
/// free in a unique index still being built.
pub const DEFAULT_UNIQUE_ADMISSION_READ_LIMIT: u64 = 100_000;

/// How long a statement creating an index waits for its build by default.
pub const DEFAULT_STATEMENT_WAIT: Duration = Duration::from_secs(60);

/// The most repairs one commit of a check writes by default.
pub const DEFAULT_CHECK_REPAIR_BATCH: usize = 512;

/// Bytes of expected entries a check pass holds in memory by default.
pub const DEFAULT_CHECK_MEMORY: usize = 64 * 1024 * 1024;

/// The most disagreements a check repairs entry by entry by default.
pub const DEFAULT_CHECK_MAX_REPAIRS: u64 = 10_000;

/// How often every index is checked by default: once a day.
pub const DEFAULT_CHECK_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);

impl Default for IndexBuildConfig {
    fn default() -> Self {
        Self {
            max_running: 2,
            older_transactions_wait: super::build::DEFAULT_OLDER_TRANSACTIONS_WAIT,
            unique_admission_read_limit: DEFAULT_UNIQUE_ADMISSION_READ_LIMIT,
            statement_wait: DEFAULT_STATEMENT_WAIT,
            check_repair_batch: DEFAULT_CHECK_REPAIR_BATCH,
            check_memory: DEFAULT_CHECK_MEMORY,
            check_max_repairs: DEFAULT_CHECK_MAX_REPAIRS,
            check_interval: Some(DEFAULT_CHECK_INTERVAL),
            reconcile_page: DEFAULT_RECONCILE_PAGE,
            fold_page: DEFAULT_FOLD_PAGE,
            maintenance_page_bytes: DEFAULT_MAINTENANCE_PAGE_BYTES,
        }
    }
}

impl IndexBuildConfig {
    /// At least one build runs, or none would ever start; a check repairs at
    /// least one entry per commit, and a placement or fold moves at least
    /// one per commit, or it would never advance.
    fn normalized(self) -> Self {
        Self {
            max_running: self.max_running.max(1),
            check_repair_batch: self.check_repair_batch.max(1),
            reconcile_page: self.reconcile_page.max(1),
            fold_page: self.fold_page.max(1),
            ..self
        }
    }
}

/// Where a build an executor of this process holds stands now. Kept in
/// memory: it changes every page, and only the outcome is durable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildPhase {
    /// Waiting for a seat: as many builds as the engine runs at once are
    /// filling indexes.
    AwaitingSeat,
    /// Waiting for the transactions opened before the index to end.
    AwaitingOlderTransactions,
    /// Filling the index; the records indexed so far, `None` for a build
    /// that does not report them.
    Indexing {
        /// Records indexed so far.
        indexed: Option<u64>,
    },
}

/// One build as inspection shows it: its durable record when it has one (a
/// member's own build has none) and, while an executor of this process
/// holds it, where it stands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildStatus {
    /// The generation the build fills, and the operation that identifies
    /// it.
    pub generation: GenerationId,
    /// The build's record in the catalog.
    pub record: Option<IndexBuildRecord>,
    /// Where it stands on this process's executor.
    pub phase: Option<BuildPhase>,
    /// The index the record names, while its definition exists. `None`
    /// once the index is withdrawn or dropped.
    pub index: Option<BuildIndex>,
}

impl BuildStatus {
    /// Nodes indexed so far: the executor's live count while it fills,
    /// else the record's. Progress, not proof of coverage.
    pub fn indexed(&self) -> Option<u64> {
        match (&self.phase, &self.record) {
            (Some(BuildPhase::Indexing { indexed: Some(n) }), _) => Some(*n),
            (_, Some(record)) => Some(record.indexed),
            (_, None) => None,
        }
    }

    /// Why the build failed, once it has.
    pub fn failure(&self) -> Option<&str> {
        match self.record.as_ref().map(|r| &r.state) {
            Some(BuildState::Failed { reason, .. }) => Some(reason),
            _ => None,
        }
    }

    /// The values the index could not hold, when that is why the build
    /// failed.
    pub fn index_entry_refusal(&self) -> Option<coordinode_core::index::derive::EntryError> {
        match self.record.as_ref().map(|r| &r.state) {
            Some(BuildState::Failed {
                cause: Some(coordinode_modality::FailureCause::IndexEntry(entry)),
                ..
            }) => Some(*entry),
            _ => None,
        }
    }
}

/// The index a build fills, as inspection names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildIndex {
    /// The index's name; `None` for an unnamed index.
    pub name: Option<String>,
    /// The label whose nodes it covers; empty for the built-in label lookup,
    /// which covers every label.
    pub label: String,
    /// Whether it is the namespace's built-in label lookup, which no DDL
    /// declares and every store keeps.
    pub builtin: bool,
}

impl BuildIndex {
    /// How inspection names the index `id`, while its definition exists: the
    /// names of the definition read, charged with it to `held`.
    fn read(
        store: &LocalIndexStore<'_>,
        id: super::definition::IndexId,
        held: &mut MemoryCharge<'_>,
    ) -> Result<Option<Self>, StoreError> {
        let def = store.definition_for_placement(id, held)?;
        Ok(def.map(|def| Self {
            name: def.descriptor.name,
            label: def.descriptor.label,
            builtin: def.descriptor.index_type == super::IndexType::Labels,
        }))
    }
}

/// The build of a full-text index over `properties` of `label`: each
/// property's index is filled from the texts the member stores, its other
/// changes held back from before the scan, so a commit after the scan starts
/// reaches it through the text worker and lands after the backfill rather
/// than under it. Returns how many distinct nodes it indexed.
pub fn text_build(label: String, properties: Vec<String>) -> LocalBuild {
    Box::new(move |env: &dyn BuildEnvironment| {
        let registry = env
            .text_registry()
            .ok_or_else(|| BuildError::Other("this member keeps no full-text indexes".into()))?;
        let fields = env.fields().map_err(BuildError::Other)?;
        let mut nodes = rustc_hash::FxHashSet::default();
        for property in &properties {
            registry
                .rebuild_index(&label, property, |language| {
                    let (texts, held) = super::text_registry::stored_texts(
                        env.engine(),
                        env.shard_id(),
                        &fields,
                        &label,
                        (property, language),
                        crate::executor::runner::wall_clock_us(),
                    )
                    .map_err(String::from)?;
                    nodes.extend(texts.iter().filter(|t| t.text.is_some()).map(|t| t.node_id));
                    Ok((texts, held))
                })
                .map_err(|e| BuildError::Other(format!("backfill text index: {e}")))?;
        }
        Ok(nodes.len() as u64)
    })
}

/// How long one move of a build or check record keeps retrying against
/// other commits on the record. A catalog change waiting for its turn
/// reserves the keys it writes for as long as it may wait, and refuses every
/// other commit on them meanwhile, so a mover retries for that long: it then
/// lands after the change. A record moves a few times in its life (taken,
/// published or failed, cancelled), so a mover still losing past this faces
/// a fault, not contention.
pub const MOVE_PATIENCE: Duration = crate::executor::runner::CATALOG_ADMISSION_WAIT;

/// The pause before the first retry of a move, doubled before each later
/// one up to [`MOVE_PAUSE_MAX`]: a commit that moved the record is usually
/// applied within a log write, and the doubling stops a mover from spinning
/// through a longer wait.
const MOVE_PAUSE: Duration = Duration::from_millis(1);

/// The longest pause between two retries of a move.
const MOVE_PAUSE_MAX: Duration = Duration::from_millis(50);

/// The attempts of one move: the first at once, each later one after a
/// pause, until [`MOVE_PATIENCE`] has passed since the first.
pub(crate) fn move_attempts() -> MoveAttempts {
    MoveAttempts {
        deadline: Instant::now() + MOVE_PATIENCE,
        pause: None,
    }
}

/// The iterator [`move_attempts`] returns.
pub(crate) struct MoveAttempts {
    deadline: Instant,
    /// The pause before the next retry; `None` before the first attempt.
    pause: Option<Duration>,
}

impl MoveAttempts {
    /// The time left to the move, none past its end: what an attempt may
    /// wait for a commit of the records it writes.
    fn left(&self) -> Duration {
        // Past the deadline the time left is none, not negative.
        self.deadline.saturating_duration_since(Instant::now())
    }
}

impl Iterator for MoveAttempts {
    type Item = ();

    fn next(&mut self) -> Option<()> {
        let Some(pause) = self.pause else {
            self.pause = Some(MOVE_PAUSE);
            return Some(());
        };
        let now = Instant::now();
        if now >= self.deadline {
            return None;
        }
        std::thread::sleep(pause.min(self.deadline - now));
        // Bounded by MOVE_PAUSE_MAX, far from Duration's range.
        self.pause = Some((pause * 2).min(MOVE_PAUSE_MAX));
        Some(())
    }
}

/// The message a panic carried, as a build failure states it.
fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<&'static str>()
        .map(|s| (*s).to_string())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic in the build executor".to_string())
}

/// How often a waiter whose executor lost the build looks at the record: a
/// member learns of what another one commits by reading it. Its own end and
/// its statement's stop wake it in between.
const LOST_POLL: Duration = Duration::from_millis(20);

/// When a wait for an outcome reached elsewhere ends without it.
#[derive(Clone, Copy)]
struct WaitEnd<'q> {
    /// The end the caller set.
    at: Option<Instant>,
    /// The statement that waits, when one does: its cancellation or its
    /// deadline ends the wait, and nothing else.
    statement: Option<&'q QueryBudget>,
}

impl<'q> WaitEnd<'q> {
    /// The end of a wait of `timeout` from now (`None`: no end of its own).
    ///
    /// # Errors
    ///
    /// The clock cannot represent the end.
    fn after(
        timeout: Option<Duration>,
        statement: Option<&'q QueryBudget>,
    ) -> Result<Self, StoreError> {
        let at = timeout.map(end_of_wait).transpose()?;
        Ok(Self { at, statement })
    }

    /// Whether the caller's end has come. Asked once the outcome was looked
    /// for: one already reached is told first.
    ///
    /// # Errors
    ///
    /// The statement was cancelled or its deadline has passed.
    fn come(&self) -> Result<bool, StoreError> {
        if let Some(statement) = self.statement {
            statement.check()?;
        }
        Ok(self.at.is_some_and(|at| Instant::now() >= at))
    }

    /// Sleep until one of `watched` changes, this end comes or the statement
    /// is stopped.
    fn wait(&self, watched: &[(&Changes, u64)]) {
        wait_past(watched, self.at, self.statement);
    }

    /// Sleep before the next look at a record another executor writes,
    /// unless this end or the statement's comes first.
    fn rest(&self) {
        let look = Instant::now().checked_add(LOST_POLL);
        wait_past(&[], self.at.into_iter().chain(look).min(), self.statement);
    }
}

/// A token for one take of a build, never handed out twice: unique within
/// this process by the counter, and across processes (a member that died, or
/// another member) by the seed, drawn from the clock and process id once.
fn next_token() -> u64 {
    static SEED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let seed = *SEED.get_or_init(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64)
            ^ u64::from(std::process::id()).rotate_left(32)
    });
    // An identifier, not a quantity: wrapping keeps it distinct.
    seed.wrapping_add(NEXT.fetch_add(1, Ordering::Relaxed))
}

/// The engine-owned executor of index builds: one thread per build taken,
/// at most a bounded number filling indexes at once, the rest waiting with
/// their builds accepted.
#[derive(Clone)]
pub struct IndexBuildService {
    shared: Arc<Shared>,
}

/// The end of a wait of `wait` starting now.
pub(crate) fn end_of_wait(wait: Duration) -> Result<Instant, StoreError> {
    Instant::now().checked_add(wait).ok_or_else(|| {
        StoreError::Invariant(format!(
            "a wait of {wait:?} ends past what the clock can represent"
        ))
    })
}

impl IndexBuildService {
    /// A service running builds over `env` as `config` says.
    pub fn new(env: Arc<dyn BuildEnvironment>, config: IndexBuildConfig) -> Self {
        Self {
            shared: Arc::new(Shared {
                env,
                config: parking_lot::RwLock::new(config.normalized()),
                slots: parking_lot::Mutex::new(FxHashMap::default()),
                finished: Changes::default(),
                running: parking_lot::Mutex::new(0),
                vacancy: parking_lot::Condvar::new(),
                phases: parking_lot::Mutex::new(FxHashMap::default()),
                covered: parking_lot::Mutex::new(FxHashMap::default()),
                stopping: core::sync::atomic::AtomicBool::new(false),
                executors: parking_lot::Mutex::new(Vec::new()),
                folding: folding::FoldRequests::default(),
                checks: parking_lot::Mutex::new(FxHashMap::default()),
                check_done: Changes::default(),
                last_sweep: parking_lot::Mutex::new(None),
                check_queue: parking_lot::Mutex::new(integrity::CheckQueue::default()),
                local_checks: parking_lot::Mutex::new(rustc_hash::FxHashSet::default()),
                local_queue: parking_lot::Mutex::new(integrity::CheckQueue::default()),
                copy_source: parking_lot::RwLock::new(None),
            }),
        }
    }

    /// Stop every executor of this process and wait for each to end: a
    /// backfill stops before its next page, a build waiting for a seat does
    /// not start, and no new build starts. A build stopped this way keeps
    /// its record running, and the next process to open the storage
    /// finishes it. Call before the storage closes.
    pub fn shutdown(&self) {
        self.shared
            .stopping
            .store(true, core::sync::atomic::Ordering::Release);
        self.shared.env.registry().wake_reporters();
        // A backfill waiting for a commit its page's snapshot lags ends its
        // wait, reading the flag under the lock it parks on.
        self.shared.env.engine().pending_commits().wake_waiters();
        // A certification waiting for the search indexes ends its wait.
        if let Some(text) = self.shared.env.text_registry() {
            text.held_changes().changed();
        }
        if let Some(vector) = self.shared.env.vector_registry() {
            vector.held_changes().changed();
        }
        {
            // Under the lock the seat waiters check the flag with, so none
            // misses this wake.
            let _running = self.shared.running.lock();
            self.shared.vacancy.notify_all();
        }
        self.shared.folding.stop();
        let executors = std::mem::take(&mut *self.shared.executors.lock());
        for executor in executors {
            // The build itself runs under `catch_unwind`; a join error is a
            // panic in settling it, which the next opening resumes from.
            if let Err(panic) = executor.join() {
                tracing::error!(
                    panic = panic_message(&*panic),
                    "an index build executor panicked while settling its build"
                );
            }
        }
    }

    /// The last node key the backfill of `generation` running on this
    /// process has committed entries through; `None` when no executor here
    /// runs it or it has committed no page yet. The copy returned is charged
    /// to `held` before it is made.
    ///
    /// # Errors
    ///
    /// The budget's refusal.
    pub fn covered_through(
        &self,
        generation: GenerationId,
        held: &mut coordinode_core::budget::MemoryCharge<'_>,
    ) -> Result<Option<Vec<u8>>, coordinode_core::budget::BudgetStop> {
        let covered = self.shared.covered.lock();
        let Some(key) = covered.get(&generation) else {
            return Ok(None);
        };
        // Bytes of memory about to exist: fits in u64.
        held.grow(key.len() as u64)?;
        Ok(Some(key.clone()))
    }

    /// How the service runs builds now.
    pub fn config(&self) -> IndexBuildConfig {
        *self.shared.config.read()
    }

    /// Retune the service while it runs. A higher `max_running` seats
    /// waiting builds at once; a lower one lets the running builds finish
    /// and seats no more until fewer run. A new `older_transactions_wait`
    /// applies to backfills that start after the call.
    pub fn set_config(&self, config: IndexBuildConfig) {
        *self.shared.config.write() = config.normalized();
        // Under the seat lock, so a build checking the limit either sees the
        // new one or is already waiting when the wakeup comes.
        let _running = self.shared.running.lock();
        self.shared.vacancy.notify_all();
    }

    /// Run the build of `generation` on an executor of this process, unless
    /// one already has it; that of a vector index declared without a dimension
    /// runs by [`Self::submit_vector`] instead. A submitter that waits for the build from inside a
    /// transaction of its own releases it from the backfill's wait first
    /// ([`Transaction::release_from_schema_waits`](coordinode_storage::engine::transaction::Transaction::release_from_schema_waits)).
    ///
    /// # Errors
    ///
    /// The executor thread could not be started.
    pub fn submit(&self, generation: GenerationId) -> Result<(), String> {
        self.spawn(generation, Slot::Running { local: false }, move |shared| {
            shared.execute(generation)
        })
        .map(|_| ())
    }

    /// Run `build`, a build this member runs for itself, as the build of
    /// `generation` on an executor of this process, unless one already has
    /// it. It takes a seat like any other build, and [`Self::wait`] reports
    /// its outcome.
    ///
    /// # Errors
    ///
    /// The executor thread could not be started.
    pub fn run_local(&self, generation: GenerationId, build: LocalBuild) -> Result<(), String> {
        self.spawn(generation, Slot::Running { local: true }, move |shared| {
            let _seat = shared.seat(generation);
            shared.set_phase(generation, BuildPhase::Indexing { indexed: None });
            Executed::Outcome(match build(shared.env.as_ref()) {
                Ok(indexed) => IndexBuildOutcome::Published {
                    indexed: Some(indexed),
                },
                Err(e) => IndexBuildOutcome::Failed(e),
            })
        })
        .map(|_| ())
    }

    /// Run `work` for the build of `generation` on a thread of its own,
    /// unless an executor of this process already has the build, and keep
    /// its outcome for the waiters. It is held as `running` meanwhile.
    /// Returns whether `work` was taken; one that was not is dropped.
    fn spawn(
        &self,
        generation: GenerationId,
        running: Slot,
        work: impl FnOnce(&Arc<Shared>) -> Executed + Send + 'static,
    ) -> Result<bool, String> {
        if self
            .shared
            .stopping
            .load(core::sync::atomic::Ordering::Acquire)
        {
            return Err("the index build service is shutting down".into());
        }
        if !self.shared.occupy(generation, running) {
            return Ok(false);
        }
        let shared = Arc::clone(&self.shared);
        let started = start_executor(generation, move || shared.run_executor(generation, work));
        match started {
            Ok(executor) => {
                self.shared.keep_executor(executor);
                Ok(true)
            }
            Err(e) => {
                self.shared.slots.lock().remove(&generation);
                // One that found it running meanwhile looks at the record.
                self.shared.finished.changed();
                Err(format!("start the build executor: {e}"))
            }
        }
    }

    /// The outcome of the build of `generation`, waiting up to `timeout`
    /// (`None`: until it has one). `None` when it has none yet. Waiting
    /// cancels nothing.
    ///
    /// # Errors
    ///
    /// The build record could not be read; a `timeout` whose end the clock
    /// cannot represent, refused before any wait.
    pub fn wait(
        &self,
        generation: GenerationId,
        timeout: Option<Duration>,
    ) -> Result<Option<IndexBuildOutcome>, StoreError> {
        self.wait_to(generation, WaitEnd::after(timeout, None)?)
    }

    /// [`Self::wait`] of the statement `statement` pays for: its
    /// cancellation or its deadline ends the wait too. An outcome already
    /// reached is returned to a stopped statement as well, and the build goes
    /// on without one that left. Nothing of the build is charged to it.
    ///
    /// # Errors
    ///
    /// As [`Self::wait`]; [`StoreError::Budget`] when the statement was stopped.
    pub(crate) fn wait_within(
        &self,
        generation: GenerationId,
        timeout: Option<Duration>,
        statement: &QueryBudget,
    ) -> Result<Option<IndexBuildOutcome>, StoreError> {
        self.wait_to(generation, WaitEnd::after(timeout, Some(statement))?)
    }

    /// When the wait of a statement starting now ends
    /// ([`IndexBuildConfig::statement_wait`]): one end for everything the
    /// statement waits for.
    ///
    /// # Errors
    ///
    /// A configured wait whose end the clock cannot represent.
    pub fn statement_deadline(&self) -> Result<Instant, StoreError> {
        end_of_wait(self.config().statement_wait)
    }

    /// What a change of the catalog does when `refused`: overlapping an
    /// earlier change whose parts are not folded back yet, it waits for them
    /// until `until` or until `cancelled` resolves, and is made again (`Ok`)
    /// on a new transaction, the refused one ended before this call. The
    /// service is a handle of its own: a caller reaching the database through
    /// a lock waits on a clone with the lock released.
    ///
    /// # Errors
    ///
    /// `refused` itself, when it is any other refusal or the parts were not
    /// folded back by `until`; [`BudgetStop::Cancelled`] for a cancelled
    /// call; the index catalog could not be read.
    ///
    /// [`BudgetStop::Cancelled`]: coordinode_core::budget::BudgetStop::Cancelled
    pub fn outwait_fold(
        &self,
        refused: crate::executor::runner::ExecutionError,
        until: Instant,
        cancelled: Option<coordinode_core::budget::Thrown<'_>>,
    ) -> Result<(), crate::executor::runner::ExecutionError> {
        use crate::executor::runner::ExecutionError;
        let ExecutionError::Modality(StoreError::PartsNotFolded { label, .. }) = &refused else {
            return Err(refused);
        };
        // Parts of other labels are not waited for.
        let left =
            self.shared
                .await_parts_folded(&|part| part.label == *label, until, cancelled)?;
        match left {
            None => Ok(()),
            Some(why) => {
                tracing::info!(%refused, %why, "a change stopped waiting for an earlier one");
                Err(refused)
            }
        }
    }

    /// [`Self::wait`] up to `deadline` (`None`: until it has an outcome), a
    /// caller's proven end: several waits within one budget share it. The
    /// cancellation and the deadline of `statement` end it too, the build
    /// going on.
    ///
    /// # Errors
    ///
    /// [`StoreError::Budget`] when `statement` was stopped before the build
    /// had an outcome; the build record could not be read.
    pub fn wait_until(
        &self,
        generation: GenerationId,
        deadline: Option<Instant>,
        statement: Option<&QueryBudget>,
    ) -> Result<Option<IndexBuildOutcome>, StoreError> {
        let end = WaitEnd {
            at: deadline,
            statement,
        };
        self.wait_to(generation, end)
    }

    /// The outcome of the build of `generation`, waited for up to `end`.
    fn wait_to(
        &self,
        generation: GenerationId,
        end: WaitEnd<'_>,
    ) -> Result<Option<IndexBuildOutcome>, StoreError> {
        let finished = &self.shared.finished;
        loop {
            // Before the slot is read: an executor ending after that ends
            // the wait below.
            let seen = finished.seen();
            match self.shared.slots.lock().get(&generation) {
                Some(Slot::Done(outcome)) => return Ok(Some(outcome.clone())),
                Some(Slot::Running { .. }) => {}
                // Another executor finishes it, or no executor of this
                // process has it: the record answers.
                Some(Slot::Lost) | None => break,
            }
            #[cfg(any(test, feature = "test-hooks"))]
            on_operation_wait();
            if end.come()? {
                return Ok(None);
            }
            end.wait(&[(finished, seen)]);
        }
        self.follow_record(generation, end)
    }

    /// The outcome an executor of this process reached for the build of
    /// `generation`, once it ends; `None` when none had the build, or the one
    /// that had it ended without an outcome: it could not take the build, or
    /// another executor took it over. Unlike [`Self::wait`], it does not
    /// follow the record.
    pub fn wait_here(&self, generation: GenerationId) -> Option<IndexBuildOutcome> {
        let finished = &self.shared.finished;
        loop {
            let seen = finished.seen();
            match self.shared.slots.lock().get(&generation) {
                Some(Slot::Done(outcome)) => return Some(outcome.clone()),
                Some(Slot::Running { .. }) => {}
                Some(Slot::Lost) | None => return None,
            }
            wait_past(&[(finished, seen)], None, None);
        }
    }

    /// How many waits for a build of this process are asleep now, for a test
    /// acting once a statement has begun to wait.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn waiting(&self) -> usize {
        self.shared.finished.waiting()
    }

    /// Wait on the record of `generation` until it carries an outcome, up to
    /// `end`.
    fn follow_record(
        &self,
        generation: GenerationId,
        end: WaitEnd<'_>,
    ) -> Result<Option<IndexBuildOutcome>, StoreError> {
        let store = LocalIndexStore::new(self.shared.env.engine());
        loop {
            if namespace_dropped(self.shared.env.as_ref())? {
                return Ok(Some(IndexBuildOutcome::Cancelled));
            }
            let outcome = match store.load_build(generation)? {
                // A number no build has may be a certification's.
                None => certify::certification_outcome(&store, generation)?
                    .unwrap_or(Some(IndexBuildOutcome::Cancelled)),
                Some((record, _)) => terminal_outcome(&record.state),
            };
            if outcome.is_some() {
                return Ok(outcome);
            }
            if end.come()? {
                return Ok(None);
            }
            end.rest();
        }
    }

    /// Cancel the build of `generation`: its record is cancelled and, in the
    /// same commit, an index being created is withdrawn with the constraint
    /// that owns it, and an index being rebuilt is kept, failed. `false`
    /// when the build already had an outcome. An executor running it stops
    /// at its next page. A cancellation that meets another move of the
    /// build reads the record again and retries, until the build is
    /// cancelled or has an outcome of its own.
    ///
    /// # Errors
    ///
    /// A storage failure, a commit failure other than a conflict, or moves
    /// kept winning for [`MOVE_PATIENCE`].
    pub fn cancel(&self, generation: GenerationId) -> Result<bool, String> {
        let env = self.shared.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        for () in move_attempts() {
            let Some((mut record, version)) = store.load_build(generation).map_err(text)? else {
                // A number no build has may be a certification's, or that of
                // a vector index declared with its dimension, whose graph
                // this member builds with nothing recorded.
                return Ok(self.cancel_certification(generation)?
                    || env
                        .vector_registry()
                        .is_some_and(|registry| registry.cancel_build(generation)));
            };
            if record.state.is_terminal() {
                return Ok(false);
            }
            let def = store
                .load_definition(record.index)
                .map_err(text)?
                .filter(|d| d.generation == generation);
            // Read with the definition it conditions on, so a change between
            // the two reads cannot pair a newer version with the older one.
            let def_version = match &def {
                Some(def) => match store.definition_version_as(def).map_err(text)? {
                    Some(version) => Some(version),
                    None => continue,
                },
                None => None,
            };
            record.state = BuildState::Cancelled;
            let committed = {
                let mut txn = begin_catalog_move(env);
                store
                    .put_build_txn(&mut txn, &record, Some(version))
                    .map_err(text)?;
                if let Some(def) = &def {
                    store
                        .expect_definition_txn(&mut txn, def.id, def_version)
                        .map_err(text)?;
                    match stage_failure(env, &mut txn, def, record.on_failure, "cancelled") {
                        Err(e) if is_being_applied(&e) => continue,
                        staged => staged.map_err(text)?,
                    }
                }
                env.commit_catalog(&mut txn)
            };
            match committed {
                Ok(()) => {
                    if let Some(def) = def {
                        settle_registry(env, def, record.on_failure, "cancelled").map_err(text)?;
                    }
                    return Ok(true);
                }
                Err(e) if is_contention(&e) => continue,
                Err(e) => return Err(e.to_string()),
            }
        }
        Err(format!(
            "the build of generation {} kept moving under the cancellation",
            generation.as_raw()
        ))
    }

    /// Take up every build the catalog records without an outcome, as after
    /// a restart: each is submitted to an executor of this process. A vector
    /// index whose stored vectors nothing says the dimension of gets a build
    /// recorded for it first. Returns their generations.
    ///
    /// # Errors
    ///
    /// The records or the index of one could not be read or written, or an
    /// executor could not be started. The builds not submitted stay as
    /// recorded, for another call.
    pub fn resume(&self) -> Result<Vec<GenerationId>, String> {
        self.record_missing_surveys()?;
        let store = LocalIndexStore::new(self.shared.env.engine());
        let mut resumed = Vec::new();
        for record in store.list_builds().map_err(text)? {
            if !record.state.is_terminal() {
                match self.vector_to_survey(&record).map_err(text)? {
                    Some(def) => self.resume_vector(def)?,
                    None => self.submit(record.generation)?,
                }
                resumed.push(record.generation);
            }
        }
        resumed.extend(self.resume_certifications()?);
        Ok(resumed)
    }

    /// Make sure the namespace has its label lookup, maintained by every
    /// write and filled from the stored nodes by a build of its own: one is
    /// published building with that build admitted when the catalog has
    /// none, and one a build left failed is rebuilt into a fresh generation.
    /// The build runs on this process's executor; nothing waits for it, and
    /// label scans read the records until it publishes the lookup ready.
    /// Returns the generation being built, `None` when nothing was to do or
    /// this member takes no writes.
    ///
    /// # Errors
    ///
    /// The catalog could not be read or written, or the executor could not
    /// start.
    pub fn provision_label_lookup(&self) -> Result<Option<GenerationId>, String> {
        match self.provision_label_lookup_for_change() {
            Ok(generation) => Ok(generation),
            // Another catalog change came first, or this member takes no
            // writes: whoever does provisions it, and this work tries again.
            Err(LookupProvisioningError::Refused(e))
                if is_contention(&e) || cannot_move_here(&e) =>
            {
                Ok(None)
            }
            Err(LookupProvisioningError::Refused(e)) => Err(e.to_string()),
            Err(LookupProvisioningError::Failed(reason)) => Err(reason),
        }
    }

    /// [`Self::provision_label_lookup`] for a catalog change about to read
    /// the catalog: a lookup in the catalog once the provisioning ends is
    /// the one in force, whoever published it, and the change goes on with
    /// it; a refusal that leaves none is returned as the commit gave it, so
    /// the change fails for its real cause (this member does not lead, a
    /// catalog change met it, the wait ran out).
    ///
    /// # Errors
    ///
    /// [`LookupProvisioningError::Refused`] with the commit's refusal, or
    /// [`LookupProvisioningError::Failed`] when the catalog could not be
    /// read or written or the executor could not start.
    pub fn provision_label_lookup_for_change(
        &self,
    ) -> Result<Option<GenerationId>, LookupProvisioningError> {
        let env = self.shared.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        match store.label_lookup().map_err(text)? {
            Some(def) if matches!(def.state, IndexState::Failed { .. }) => {
                let rebuilt = self.rebuild(def)?;
                Ok(Some(rebuilt.generation))
            }
            Some(_) => Ok(None),
            None => {
                let mut descriptor = crate::index::IndexDescriptor::label_lookup();
                // Every member keys the postings the executing member staged;
                // the lookup interprets nothing a member would derive.
                descriptor.maintenance = coordinode_modality::IndexMaintenance {
                    profile: coordinode_modality::IndexProfile::Resolved,
                    source: coordinode_modality::ProfileSource::Override,
                    epoch: 1,
                };
                let mut published = None;
                let committed = {
                    let mut txn = begin_catalog_move(env);
                    match store
                        .publish_label_lookup_txn(&mut txn, descriptor)
                        .map_err(text)?
                    {
                        Some(def) => {
                            store
                                .put_build_txn(
                                    &mut txn,
                                    &IndexBuildRecord::accepted(
                                        def.id,
                                        def.generation,
                                        BuildFailure::Keep,
                                    ),
                                    None,
                                )
                                .map_err(text)?;
                            published = Some(def);
                            // A provisioning or catalog change already
                            // admitted on these keys, or waiting on them, is
                            // waited out behind rather than refused into:
                            // once it ends, the catalog shows whether it
                            // published the lookup, not a commit on its way.
                            txn.wait_in_turn_for_overlapping_commits(
                                crate::executor::runner::CATALOG_ADMISSION_WAIT,
                            );
                            env.commit_catalog(&mut txn)
                        }
                        None => Ok(()),
                    }
                };
                match (committed, published) {
                    (Ok(()), Some(def)) => {
                        env.registry()
                            .register_published(env.engine(), def.id)
                            .map_err(|e| e.to_string())?;
                        // Registered before this boundary: a transaction
                        // opened after it maintains the lookup.
                        let engine = env.engine();
                        let boundary = engine.snapshot_boundary();
                        let quiet = engine
                            .await_transactions_through(
                                boundary,
                                std::time::Duration::ZERO,
                                std::time::Duration::ZERO,
                            )
                            .is_ok();
                        self.submit(def.generation)?;
                        // Nothing stored for the build to read: it publishes
                        // at once, so wait for it here rather than let the
                        // first writes of a new store meet its publication.
                        if quiet && !holds_nodes_at(env, boundary).map_err(text)? {
                            self.wait_here(def.generation);
                        }
                        Ok(Some(def.generation))
                    }
                    (Ok(()), None) => Ok(None),
                    // Another writer published it first: that lookup is the
                    // one in force. A refusal that left none keeps its cause.
                    (Err(e), _) => match store.label_lookup().map_err(text)? {
                        Some(def) if !matches!(def.state, IndexState::Failed { .. }) => Ok(None),
                        _ => Err(LookupProvisioningError::Refused(e)),
                    },
                }
            }
        }
    }

    /// Every build the catalog records, and every build an executor of this
    /// process holds, each with its record and where it stands here.
    ///
    /// # Errors
    ///
    /// The records could not be read.
    pub fn builds(&self) -> Result<Vec<BuildStatus>, StoreError> {
        let budget = QueryBudget::new(u64::MAX);
        let mut out = Vec::new();
        self.visit_builds(&budget.empty_charge(), |status| {
            out.push(status);
            Ok::<_, StoreError>(())
        })?;
        Ok(out)
    }

    /// The builds [`Self::builds`] lists, in generation order, handed to
    /// `visit` one at a time. What the listing holds is charged to the budget
    /// of `within` before it is allocated and returned with it; what a
    /// visitor keeps it pays for itself.
    ///
    /// # Errors
    ///
    /// As [`Self::builds`]; [`StoreError::Budget`] when the budget refuses;
    /// whatever `visit` refuses with.
    pub(crate) fn visit_builds<E: From<StoreError>>(
        &self,
        within: &MemoryCharge<'_>,
        mut visit: impl FnMut(BuildStatus) -> Result<(), E>,
    ) -> Result<(), E> {
        let store = LocalIndexStore::new(self.shared.env.engine());
        // The builds running here, to place those without a record among the
        // recorded ones. Where each stands is read when it is shown.
        let mut held = within.empty_like();
        let mut here = {
            let phases = self.shared.phases.lock();
            held.grow((phases.len() * core::mem::size_of::<GenerationId>()) as u64)
                .map_err(StoreError::from)?;
            let mut here = Vec::with_capacity(phases.len());
            here.extend(phases.keys().copied());
            here
        };
        here.sort_unstable();
        let mut here = here.into_iter().peekable();
        let phase_of = |generation| self.shared.phases.lock().get(&generation).copied();
        let unrecorded = |generation| {
            // A build that ended meanwhile left nothing to show.
            phase_of(generation).map(|phase| BuildStatus {
                generation,
                record: None,
                phase: Some(phase),
                index: None,
            })
        };
        store.visit_builds(within, |record| {
            while let Some(earlier) = here.next_if(|g| *g < record.generation) {
                unrecorded(earlier).map_or(Ok(()), &mut visit)?;
            }
            here.next_if_eq(&record.generation);
            let mut shown = within.empty_like();
            visit(BuildStatus {
                generation: record.generation,
                phase: phase_of(record.generation),
                index: BuildIndex::read(&store, record.index, &mut shown)?,
                record: Some(record),
            })
        })?;
        here.filter_map(unrecorded).try_for_each(visit)
    }

    /// The build of `generation` as [`Self::builds`] shows it, after waiting
    /// up to `wait` for it to reach an outcome; `None` when neither the
    /// catalog records it nor an executor of this process holds it. Waiting
    /// cancels nothing.
    ///
    /// # Errors
    ///
    /// The record could not be read.
    pub fn status(
        &self,
        generation: GenerationId,
        wait: Duration,
    ) -> Result<Option<BuildStatus>, StoreError> {
        let budget = QueryBudget::new(u64::MAX);
        self.status_within(generation, wait, &mut budget.empty_charge())
    }

    /// [`Self::status`] charged to `held` before it is read: `held` is kept
    /// as long as the status is, and the wait ends with the statement it
    /// belongs to.
    ///
    /// # Errors
    ///
    /// As [`Self::status`]; [`StoreError::Budget`] when it does not fit, or the
    /// statement was stopped while it waited.
    pub(crate) fn status_within(
        &self,
        generation: GenerationId,
        wait: Duration,
        held: &mut MemoryCharge<'_>,
    ) -> Result<Option<BuildStatus>, StoreError> {
        if !wait.is_zero() {
            self.wait_within(generation, Some(wait), held.budget())?;
        }
        let store = LocalIndexStore::new(self.shared.env.engine());
        let record = store.build_within(generation, held)?;
        let phase = self.shared.phases.lock().get(&generation).copied();
        if record.is_none() && phase.is_none() {
            return Ok(None);
        }
        let index = match &record {
            Some(record) => BuildIndex::read(&store, record.index, held)?,
            None => None,
        };
        Ok(Some(BuildStatus {
            generation,
            record,
            phase,
            index,
        }))
    }

    /// The duplicates the build of `generation` repaired, in node order, as
    /// the view at `view` holds them; `None` when that view knows no such
    /// build. Both are read on the one view, whatever [`Self::status`] shows
    /// by now: an operation past the view is not known there, and one dropped
    /// past it still is. A build this member runs for itself is in no view:
    /// known while it runs, with nothing repaired. The caller holds the view.
    ///
    /// # Errors
    ///
    /// The records could not be read; the view is no longer retained.
    pub fn repairs_at(
        &self,
        view: coordinode_storage::engine::StorageSnapshot,
        generation: GenerationId,
    ) -> Result<Option<Vec<coordinode_modality::DuplicateRepairRecord>>, StoreError> {
        let budget = QueryBudget::new(u64::MAX);
        let mut repairs = Vec::new();
        let known =
            self.visit_repairs_at(view, generation, &mut budget.empty_charge(), |repair, _| {
                repairs.push(repair);
                Ok::<_, StoreError>(())
            })?;
        Ok(known.then_some(repairs))
    }

    /// The repairs [`Self::repairs_at`] lists, handed to `visit` one at a
    /// time, each charged to `paid` before it is read. Returns whether the
    /// view knows the build.
    ///
    /// # Errors
    ///
    /// As [`Self::repairs_at`]; [`StoreError::Budget`] when a record does not
    /// fit; whatever `visit` refuses with.
    pub(crate) fn visit_repairs_at<E: From<StoreError>>(
        &self,
        view: coordinode_storage::engine::StorageSnapshot,
        generation: GenerationId,
        paid: &mut MemoryCharge<'_>,
        visit: impl FnMut(
            coordinode_modality::DuplicateRepairRecord,
            &mut MemoryCharge<'_>,
        ) -> Result<(), E>,
    ) -> Result<bool, E> {
        let store = LocalIndexStore::new(self.shared.env.engine());
        if store.has_build_at(view, generation)? {
            store.visit_repairs_at(view, generation, paid, visit)?;
            return Ok(true);
        }
        Ok(matches!(
            self.shared.slots.lock().get(&generation),
            Some(Slot::Running { local: true, .. })
        ))
    }
}

/// What an executor took: the definition it fills, which every page and the
/// publication are bound to as stored, the token the build record holds, and
/// whether the build repairs the duplicates it meets.
struct Taken {
    def: IndexDefinition,
    token: u64,
    repair: Option<DuplicateRepair>,
}

/// Start the thread that runs `executor` for the build of `generation`.
fn start_executor(
    generation: GenerationId,
    executor: impl FnOnce() + Send + 'static,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    #[cfg(any(test, feature = "test-hooks"))]
    if refuses_executor() {
        return Err(std::io::Error::other("no thread for a build under test"));
    }
    std::thread::Builder::new()
        .name(format!("index-build-{}", generation.as_raw()))
        .spawn(executor)
}

impl Shared {
    /// Hold the build of `generation` as `running`, unless an executor of
    /// this process has it. Returns whether it was taken.
    fn occupy(&self, generation: GenerationId, running: Slot) -> bool {
        let mut slots = self.slots.lock();
        if matches!(slots.get(&generation), Some(Slot::Running { .. })) {
            return false;
        }
        slots.insert(generation, running);
        true
    }

    /// Run `work` for the build of `generation`, held by the caller
    /// ([`Self::occupy`]), and keep its outcome for the waiters.
    fn run_executor(
        self: &Arc<Self>,
        generation: GenerationId,
        work: impl FnOnce(&Arc<Self>) -> Executed,
    ) {
        let slot = match Executed::caught(|| work(self)) {
            Executed::Outcome(outcome) => Slot::Done(outcome),
            Executed::Lost => Slot::Lost,
        };
        self.phases.lock().remove(&generation);
        self.covered.lock().remove(&generation);
        self.slots.lock().insert(generation, slot);
        self.finished.changed();
    }

    /// Take the build of `generation`, fill its generation and publish the
    /// outcome.
    fn execute(self: &Arc<Self>, generation: GenerationId) -> Executed {
        let _seat = self.seat(generation);
        // A seat granted because the service is stopping starts nothing:
        // the build stays as recorded for the next process.
        if self.stopping.load(core::sync::atomic::Ordering::Acquire) {
            return Executed::Lost;
        }
        self.try_execute(generation)
            .unwrap_or_else(|e| Executed::Outcome(IndexBuildOutcome::Failed(BuildError::Other(e))))
    }

    fn try_execute(self: &Arc<Self>, generation: GenerationId) -> Result<Executed, String> {
        let taken = match self.take(generation)? {
            Ok(taken) => taken,
            Err(executed) => return Ok(executed),
        };
        // From here the record names this executor: whatever stops the fill,
        // an error or a panic, settles it, or no waiter could trust the
        // outcome it is told and a restart would resume a failed build.
        let filled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.fill(generation, &taken)
        }));
        let def = &taken.def;
        match filled {
            Ok(Ok(Ok(indexed))) => self.publish(generation, &taken, indexed),
            Ok(Ok(Err(BackfillError::Superseded))) => self.lost_to_mover(generation, taken.token),
            // The process is closing: the record stays running under this
            // token, and the next process to open the storage takes it over.
            Ok(Ok(Err(BackfillError::Stopped))) => Ok(Executed::Lost),
            Ok(Ok(Err(BackfillError::Duplicate(v)))) => {
                self.fail(generation, &taken, BuildError::Duplicate(v))
            }
            Ok(Ok(Err(other))) => match other.cause() {
                Some(cause) => {
                    let reason = format!("build index '{def}': {other}");
                    self.fail(generation, &taken, BuildError::of(Some(cause), reason))
                }
                None => self.fail(
                    generation,
                    &taken,
                    BuildError::Other(format!("build index '{def}': {other}")),
                ),
            },
            Ok(Err(e)) => self.fail(
                generation,
                &taken,
                BuildError::Other(format!("build index '{def}': {e}")),
            ),
            Err(panic) => self.fail(
                generation,
                &taken,
                BuildError::Other(format!("build index '{def}': {}", panic_message(&*panic))),
            ),
        }
    }

    /// Fill the generation `taken` holds. The outer error is the
    /// environment's, the inner the backfill's.
    fn fill(
        self: &Arc<Self>,
        generation: GenerationId,
        taken: &Taken,
    ) -> Result<Result<u64, BackfillError>, String> {
        let env = self.env.as_ref();
        let fields = env.fields()?;
        // A repair is a statement of its own, whose unique admission reads
        // how far this build has covered the label through the service.
        let service = IndexBuildService {
            shared: Arc::clone(self),
        };
        let repair_property = taken.repair.as_ref().map(|r| r.property.as_str());
        let repair_issuer = taken.repair.as_ref().and_then(|r| r.issuer.as_ref());
        let run_repair = |node: NodeId, old: Option<&Value>| {
            super::repair::rename_duplicate(
                &service,
                env,
                &super::repair::RepairBuild {
                    generation,
                    token: taken.token,
                    index: &taken.def,
                    property: repair_property.unwrap_or_default(),
                    issuer: repair_issuer,
                },
                node,
                old,
                &super::repair::suffix,
            )
            .map(|_| ())
        };
        let repair = repair_property.map(|property| DuplicateRepairer {
            property,
            run: &run_repair,
        });
        let progress = |p: BackfillProgress| {
            self.set_phase(
                generation,
                match p {
                    BackfillProgress::AwaitingOlderTransactions => {
                        BuildPhase::AwaitingOlderTransactions
                    }
                    BackfillProgress::Indexed(indexed) => BuildPhase::Indexing {
                        indexed: Some(indexed),
                    },
                },
            );
        };
        let covered = |through: &[u8]| {
            self.covered.lock().insert(generation, through.to_vec());
        };
        // Read before the backfill starts: a guard taken inside the expression
        // below would live as long as the whole build, and a retune waiting
        // for it would hold up every reader of the configuration.
        let older_transactions_wait = self.config.read().older_transactions_wait;
        let page_bytes = self.config.read().maintenance_page_bytes;
        Ok(Backfill {
            engine: env.engine(),
            oracle: env.oracle(),
            interner: &fields,
            shard_id: env.shard_id(),
            bind_definition: true,
            older_transactions_wait,
            progress: Some(&progress),
            covered: Some(&covered),
            repair,
            stop: Some(&self.stopping),
            page_bytes,
        }
        .run(&taken.def, &mut |txn| env.commit_page(txn)))
    }

    /// Take the build of `generation`: its record moves to running under a
    /// fresh token, conditioned on the record as read. `Err` with how the
    /// attempt ended when there is nothing to take: the build has an outcome,
    /// its index is gone (the record is then removed and the build reported
    /// cancelled), or it kept moving.
    fn take(&self, generation: GenerationId) -> Result<Result<Taken, Executed>, String> {
        let env = self.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        let cancelled = || Ok(Err(Executed::Outcome(IndexBuildOutcome::Cancelled)));
        for () in move_attempts() {
            if namespace_dropped(env).map_err(text)? {
                return cancelled();
            }
            let Some((mut record, version)) = store.load_build(generation).map_err(text)? else {
                return cancelled();
            };
            if let Some(outcome) = terminal_outcome(&record.state) {
                return Ok(Err(Executed::Outcome(outcome)));
            }
            let def = store
                .load_definition(record.index)
                .map_err(text)?
                .filter(|d| d.generation == generation);
            let token = next_token();
            // Ended before the backfill starts, which waits for every
            // transaction older than its boundary to end.
            let committed = {
                let mut txn = begin_catalog_move(env);
                match &def {
                    // The record as just read, whole: the move builds on it
                    // while its version stands, even when that write is
                    // newer than the snapshot a commit in flight holds back.
                    Some(_) => {
                        record.state = BuildState::Running { executor: token };
                        store
                            .move_build_txn(&mut txn, &record, version)
                            .map_err(text)?;
                    }
                    // The index was dropped or moved to another generation:
                    // nothing is left to build, and the record goes with it.
                    None => store
                        .delete_build_txn(&mut txn, generation, version)
                        .map_err(text)?,
                }
                env.commit_catalog(&mut txn)
            };
            match (committed, def) {
                (Ok(()), Some(def)) => {
                    return Ok(Ok(Taken {
                        def,
                        token,
                        repair: record.on_duplicate,
                    }));
                }
                (Ok(()), None) => return cancelled(),
                (Err(e), _) if is_contention(&e) => continue,
                // Nothing moved: the build is the leader's to take, and the
                // record tells this member's waiters how it ends.
                (Err(e), _) if cannot_move_here(&e) => return Ok(Err(Executed::Lost)),
                // The namespace was dropped ahead of the move, ending it.
                (Err(e), _) if namespace_gone(&e) => return cancelled(),
                (Err(e), _) => return Err(e.to_string()),
            }
        }
        Err(format!(
            "the build of generation {} kept moving while it was being taken",
            generation.as_raw()
        ))
    }

    /// Publish the taken index ready with its record moved to published, in
    /// one commit conditioned on the build record as taken and on the
    /// definition as it stands, its parts kept.
    fn publish(
        &self,
        generation: GenerationId,
        taken: &Taken,
        indexed: u64,
    ) -> Result<Executed, String> {
        let env = self.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        // Ready as it stands: a change of what a type implies proposed while
        // the build ran keeps its parts.
        let ready = |current: &IndexDefinition| {
            let mut def = current.clone();
            def.state = IndexState::Ready;
            def
        };
        let concluded = self.conclude(generation, taken, |txn, record, current| {
            record.state = BuildState::Published;
            record.indexed = indexed;
            let def = ready(current);
            store.put_definition_txn(txn, &def)?;
            if let Some(owner) = &def.owner {
                crate::executor::runner::stage_constraint_activation(
                    env.engine(),
                    txn,
                    &def.label,
                    owner,
                )?;
            }
            Ok(())
        })?;
        match concluded {
            Concluded::Landed(current) => {
                // The definition the move landed on, taken over whole: what
                // was published is it, made ready.
                let mut def = *current;
                def.state = IndexState::Ready;
                // Writers bind to the definition as registered: the published
                // one is registered first, so no writer is refused for binding
                // to the building one while the proof below is flushed.
                let revision = env.registry().local_revision(generation);
                env.registry()
                    .register_published(env.engine(), def.id)
                    .map_err(|e| e.to_string())?;
                // A completed build proves this member's copy: built from the
                // records, with every write since maintaining it. A transfer
                // of the copy carries the proof; without it the copy is only
                // unknown to a receiver.
                if let Err(e) =
                    env.registry()
                        .verified_here(env.engine(), &def, revision, self.read_time())
                {
                    tracing::warn!(generation = generation.as_raw(), error = %e,
                        "could not keep the proof of a built index copy");
                }
                Ok(Executed::Outcome(IndexBuildOutcome::Published {
                    indexed: Some(indexed),
                }))
            }
            Concluded::Ended(outcome) => Ok(Executed::Outcome(outcome)),
            Concluded::Lost => Ok(Executed::Lost),
            Concluded::Moved => self.lost_to_mover(generation, taken.token),
        }
    }

    /// Settle a build whose fill stopped with `error`: per its record, the
    /// index is withdrawn with its constraint or kept failed, with the
    /// record moved to failed, in one commit conditioned on the build record
    /// as taken and on the definition as it stands, its parts with it.
    fn fail(
        &self,
        generation: GenerationId,
        taken: &Taken,
        error: BuildError,
    ) -> Result<Executed, String> {
        let failure = self.record_failure(generation, taken, error);
        self.settle_failure(generation, taken, failure)
    }

    /// The catalog's part of [`Self::fail`]. It waits for no build's claim on
    /// a graph, so an executor filling one can make it.
    fn record_failure(
        &self,
        generation: GenerationId,
        taken: &Taken,
        error: BuildError,
    ) -> Failure {
        let env = self.env.as_ref();
        let reason = error.to_string();
        let mut on_failure = BuildFailure::Withdraw;
        let concluded = self.conclude(generation, taken, |txn, record, current| {
            record.state = BuildState::Failed {
                reason: reason.clone(),
                cause: error.cause(),
            };
            on_failure = record.on_failure;
            stage_failure(env, txn, current, record.on_failure, &reason)
        });
        Failure {
            error,
            on_failure,
            concluded,
        }
    }

    /// The rest of [`Self::fail`]: this member's registry brought in line
    /// with the recorded `failure`, and the outcome. It may wait for whoever
    /// fills the graph, so the executor has let its own claim go.
    fn settle_failure(
        &self,
        generation: GenerationId,
        taken: &Taken,
        failure: Failure,
    ) -> Result<Executed, String> {
        let def = &taken.def;
        let Failure {
            error,
            on_failure,
            concluded,
        } = failure;
        let reason = error.to_string();
        match concluded {
            Ok(Concluded::Landed(current)) => {
                settle_registry(self.env.as_ref(), *current, on_failure, &reason).map_err(text)?;
                Ok(Executed::Outcome(IndexBuildOutcome::Failed(error)))
            }
            Ok(Concluded::Ended(outcome)) => Ok(Executed::Outcome(outcome)),
            Ok(Concluded::Lost) => Ok(Executed::Lost),
            // The definition stopped being this build's: the record is
            // settled for that, not for the fill's own error.
            Ok(Concluded::Moved) => self.lost_to_mover(generation, taken.token),
            // The failure stays the answer, and what was left behind is
            // named: the index is still published, still maintained.
            Err(e) => Ok(Executed::Outcome(IndexBuildOutcome::Failed(
                BuildError::Other(format!(
                    "{reason}; the index '{def}' was not withdrawn: {e}"
                )),
            ))),
        }
    }

    /// Commit the final move of the build the executor holding `taken`
    /// took: `stage` sets the record's terminal state and stages the
    /// catalog effects on the definition as it stands now, the one taken
    /// with at most its parts changed by a change of what a type implies;
    /// the commit is conditioned on the build record still holding the
    /// executor's token and on that definition's version, and is retried
    /// while a conflicting move leaves the build the executor's.
    fn conclude(
        &self,
        generation: GenerationId,
        taken: &Taken,
        mut stage: impl FnMut(
            &mut Transaction<'_>,
            &mut IndexBuildRecord,
            &IndexDefinition,
        ) -> Result<(), StoreError>,
    ) -> Result<Concluded, String> {
        let env = self.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        let cancelled = || Ok(Concluded::Ended(IndexBuildOutcome::Cancelled));
        for () in move_attempts() {
            // A dropped namespace's records no longer tell how the build
            // stands, and nothing is published or withdrawn there.
            if namespace_dropped(env).map_err(text)? {
                return cancelled();
            }
            let Some((mut record, version)) = store.load_build(generation).map_err(text)? else {
                return cancelled();
            };
            if record.state
                != (BuildState::Running {
                    executor: taken.token,
                })
            {
                return Ok(match terminal_outcome(&record.state) {
                    Some(outcome) => Concluded::Ended(outcome),
                    None => Concluded::Lost,
                });
            }
            // The definition as it stands: the one taken, its parts perhaps
            // moved by a change of what a type implies since, is concluded
            // as it is now, parts kept. Any other is not this build's.
            let Some((current, def_version)) = store
                .definition_versioned(taken.def.id)
                .map_err(text)?
                .filter(|(current, _)| taken.def.same_except_parts(current))
            else {
                return Ok(Concluded::Moved);
            };
            let committed = {
                let mut txn = begin_catalog_move(env);
                // Conditions before the writes they guard: a direct-mode
                // engine decides a condition when it is stated and applies
                // each write as it is staged. Both records were just read
                // whole: the move builds on them while their versions
                // stand, even when those writes are newer than the
                // snapshot a commit in flight holds back.
                store
                    .build_on_definition_txn(&mut txn, taken.def.id, def_version)
                    .map_err(text)?;
                match stage(&mut txn, &mut record, &current) {
                    Err(e) if is_being_applied(&e) => continue,
                    staged => staged.map_err(text)?,
                }
                store
                    .move_build_txn(&mut txn, &record, version)
                    .map_err(text)?;
                env.commit_catalog(&mut txn)
            };
            match committed {
                Ok(()) => return Ok(Concluded::Landed(Box::new(current))),
                Err(e) if is_contention(&e) => continue,
                // The record still names this executor; the next leader
                // takes the build over and concludes it.
                Err(e) if cannot_move_here(&e) => return Ok(Concluded::Lost),
                Err(e) if namespace_gone(&e) => return cancelled(),
                Err(e) => return Err(e.to_string()),
            }
        }
        Err(format!(
            "the build of generation {} kept moving while it was being concluded",
            generation.as_raw()
        ))
    }

    /// The outcome after the executor holding `token` found its build moved:
    /// the outcome the record carries, or [`Executed::Lost`] while another
    /// executor still runs it. A record still naming this executor is
    /// settled here, never left running behind a reported outcome: removed
    /// with the build when its index was dropped or rebuilt into another
    /// generation, failed when the definition of this generation became
    /// another index.
    fn lost_to_mover(&self, generation: GenerationId, token: u64) -> Result<Executed, String> {
        let env = self.env.as_ref();
        let store = LocalIndexStore::new(env.engine());
        let cancelled = || Ok(Executed::Outcome(IndexBuildOutcome::Cancelled));
        for () in move_attempts() {
            if namespace_dropped(env).map_err(text)? {
                return cancelled();
            }
            let Some((record, version)) = store.load_build(generation).map_err(text)? else {
                return cancelled();
            };
            if let Some(outcome) = terminal_outcome(&record.state) {
                return Ok(Executed::Outcome(outcome));
            }
            if record.state != (BuildState::Running { executor: token }) {
                return Ok(Executed::Lost);
            }
            if let Some(def) = store
                .load_definition(record.index)
                .map_err(text)?
                .filter(|d| d.generation == generation)
            {
                // This generation's definition became another index (a
                // changed descriptor; a change of parts alone is built on):
                // the failure is recorded against it as it stands.
                let taken = Taken {
                    def,
                    token,
                    repair: None,
                };
                return self.fail(
                    generation,
                    &taken,
                    BuildError::Other(
                        "the index definition changed while it was being built".to_string(),
                    ),
                );
            }
            // The index was dropped: the build ends with it, and its record
            // is this executor's to remove.
            let committed = {
                let mut txn = begin_catalog_move(env);
                store
                    .delete_build_txn(&mut txn, generation, version)
                    .map_err(text)?;
                env.commit_catalog(&mut txn)
            };
            match committed {
                Ok(()) => return cancelled(),
                Err(e) if is_contention(&e) => continue,
                Err(e) if namespace_gone(&e) => return cancelled(),
                Err(e) => return Err(e.to_string()),
            }
        }
        Err(format!(
            "the build of generation {} kept moving after its index was dropped",
            generation.as_raw()
        ))
    }

    /// Keep the handle of an executor just started, for the shutdown to join.
    fn keep_executor(&self, executor: std::thread::JoinHandle<()>) {
        let mut executors = self.executors.lock();
        // Ended executors leave the list here, so it holds only the ones a
        // shutdown may have to wait for.
        executors.retain(|e| !e.is_finished());
        executors.push(executor);
    }

    /// A seat for the build of `generation` among the builds filling
    /// indexes now, waited for while all are taken; the build is shown
    /// awaiting a seat meanwhile. Released when dropped.
    fn seat(&self, generation: GenerationId) -> Seat<'_> {
        let mut running = self.running.lock();
        if *running >= self.config.read().max_running {
            self.set_phase(generation, BuildPhase::AwaitingSeat);
            while *running >= self.config.read().max_running
                && !self.stopping.load(core::sync::atomic::Ordering::Acquire)
            {
                self.vacancy.wait(&mut running);
            }
        }
        *running += 1;
        self.set_phase(generation, BuildPhase::Indexing { indexed: None });
        Seat { shared: self }
    }

    /// A seat among the builds and checks running now, waited for while all
    /// are taken, without showing a build phase: a check's generation is one
    /// whose build has long ended. Released when dropped.
    fn quiet_seat(&self) -> Seat<'_> {
        let mut running = self.running.lock();
        while *running >= self.config.read().max_running
            && !self.stopping.load(core::sync::atomic::Ordering::Acquire)
        {
            self.vacancy.wait(&mut running);
        }
        *running += 1;
        Seat { shared: self }
    }

    /// Record where the build of `generation` stands on this process.
    fn set_phase(&self, generation: GenerationId, phase: BuildPhase) {
        self.phases.lock().insert(generation, phase);
    }
}

struct Seat<'a> {
    shared: &'a Shared,
}

impl Drop for Seat<'_> {
    fn drop(&mut self) {
        *self.shared.running.lock() -= 1;
        self.shared.vacancy.notify_one();
    }
}

/// Whether a failed commit met another move, a new leader's term or a log
/// that had moved past its timestamp, so reading the record again may let the
/// mover retry.
fn is_contention(e: &CommitError) -> bool {
    matches!(
        e,
        CommitError::Conflict(_)
            | CommitError::RefusedByLog(_)
            | CommitError::LeadershipChanged { .. }
            | CommitError::RevisionMismatch { .. }
    )
}

/// Whether a move could not be staged because a record it reads is of a
/// commit still being applied; the move is made again.
fn is_being_applied(e: &StoreError) -> bool {
    matches!(
        e,
        StoreError::Storage(coordinode_storage::error::StorageError::Conflict)
    )
}

/// Whether a failed commit was refused because this member takes no writes
/// now (it does not lead, or runs another version than its group): nothing
/// moved, and the member that does takes the build.
fn cannot_move_here(e: &CommitError) -> bool {
    matches!(
        e,
        CommitError::NotLeader { .. } | CommitError::Mismatched(_)
    )
}

/// Whether the namespace `env` builds in was dropped: the drop ended every
/// build of it, and the namespace's records no longer tell how one stands.
/// An engine bound to no namespace yet has none to drop.
fn namespace_dropped(env: &dyn BuildEnvironment) -> Result<bool, StoreError> {
    let engine = env.engine();
    if !engine.is_bound() {
        return Ok(false);
    }
    let live =
        coordinode_storage::engine::metadata::live_record(engine.deployment(), engine.namespace())?;
    Ok(live.is_none())
}

/// Whether a commit of a build's move was refused because its namespace was
/// dropped ahead of it.
fn namespace_gone(e: &CommitError) -> bool {
    matches!(
        e,
        CommitError::Storage(coordinode_storage::error::StorageError::UnknownNamespace { .. })
    )
}

/// The waiter's view of a terminal state, `None` for a build in progress.
fn terminal_outcome(state: &BuildState) -> Option<IndexBuildOutcome> {
    match state {
        BuildState::Published => Some(IndexBuildOutcome::Published { indexed: None }),
        BuildState::Failed { reason, cause } => Some(IndexBuildOutcome::Failed(BuildError::of(
            *cause,
            reason.clone(),
        ))),
        BuildState::Cancelled => Some(IndexBuildOutcome::Cancelled),
        BuildState::Accepted | BuildState::Running { .. } => None,
    }
}

/// Stage what a build that ends without its index leaves: a created index
/// withdrawn, its entries cleared and its constraint withdrawn; a rebuilt
/// one kept with the definition failed, so its constraint still holds for
/// new writes.
fn stage_failure(
    env: &dyn BuildEnvironment,
    txn: &mut Transaction<'_>,
    def: &IndexDefinition,
    on_failure: BuildFailure,
    reason: &str,
) -> Result<(), StoreError> {
    let store = LocalIndexStore::new(env.engine());
    match on_failure {
        BuildFailure::Withdraw => {
            store.delete_definition_txn(txn, def)?;
            store.clear_definition_txn(txn, def)?;
            if let Some(owner) = &def.owner {
                crate::executor::runner::stage_constraint_withdrawal(
                    env.engine(),
                    txn,
                    &def.label,
                    owner,
                )?;
            }
        }
        BuildFailure::Keep => {
            let mut failed = def.clone();
            failed.state = IndexState::Failed {
                reason: reason.to_string(),
            };
            store.put_definition_txn(txn, &failed)?;
        }
    }
    Ok(())
}

/// Bring this process's registry in line with a committed failure or
/// cancellation of `def`'s build.
fn settle_registry(
    env: &dyn BuildEnvironment,
    def: IndexDefinition,
    on_failure: BuildFailure,
    reason: &str,
) -> Result<(), StoreError> {
    if takes_first_dimension(&def) {
        // Its health is the vector registry's; the other one only lists it.
        if on_failure == BuildFailure::Withdraw {
            env.registry().unregister(def.id);
        }
        if let Some(registry) = env.vector_registry() {
            match on_failure {
                BuildFailure::Withdraw => {
                    registry.cancel_build(def.generation);
                    registry.unregister_index(def.id);
                }
                BuildFailure::Keep => {
                    if let Some(health) = registry.health_handle(&def.label, def.property()) {
                        health.mark_offline(reason.to_string());
                    }
                }
            }
            registry.held_changes().changed();
        }
        return Ok(());
    }
    match on_failure {
        BuildFailure::Withdraw => env.registry().unregister(def.id),
        // As stored: failed, with the reason.
        BuildFailure::Keep => env.registry().register_published(env.engine(), def.id)?,
    }
    Ok(())
}

/// A transaction for one catalog move of a build.
fn begin(env: &dyn BuildEnvironment) -> Transaction<'_> {
    match env.oracle() {
        Some(oracle) => Transaction::begin(env.engine(), Some(oracle), oracle.next()),
        None => Transaction::new(env.engine(), None, Timestamp::ZERO, None),
    }
}

/// [`begin`] for a move of a build's own records that reads catalog records
/// and no node row (taking, concluding, cancelling or settling the build,
/// provisioning the label lookup): a commit in flight whose one effect is a
/// node row of its namespace holds back neither its view nor its
/// validation, as one outside a page's shard holds back neither of the
/// page's.
fn begin_catalog_move(env: &dyn BuildEnvironment) -> Transaction<'_> {
    match env.oracle() {
        Some(oracle) => {
            let engine = env.engine();
            let node_trees = coordinode_modality::LocalNodeStore::row_trees(engine);
            Transaction::begin_for_scan(
                engine,
                Some(oracle),
                oracle.next(),
                coordinode_storage::engine::pending::NodeScan {
                    trees: &node_trees,
                    prefix: None,
                },
            )
        }
        None => Transaction::new(env.engine(), None, Timestamp::ZERO, None),
    }
}

fn text(e: StoreError) -> String {
    e.to_string()
}

/// Whether the shard `env` indexes stores any node row at seqno `at`.
fn holds_nodes_at(env: &dyn BuildEnvironment, at: u64) -> Result<bool, StoreError> {
    coordinode_modality::LocalNodeStore::holds_rows_at(env.engine(), env.shard_id(), at)
}

#[cfg(test)]
pub(crate) mod test_env;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
