//! Backfill: fill a B-tree index with the entries of the nodes already
//! stored.
//!
//! Writers maintain the index from the moment it is registered with them. A
//! transaction that opened before then decided what to maintain without it,
//! so the backfill first waits for every such transaction to end (the wait
//! PostgreSQL's concurrent index build makes for older snapshots): after it,
//! every node write is either visible to the scan or maintains the index
//! itself.
//!
//! The shard's nodes are then read a page at a time, each page in a
//! transaction of its own whose entries commit through the caller's commit
//! path, so they replicate like any other write and no single transaction
//! grows with the data. A page that read a node a writer changed before the
//! page committed conflicts at commit (the page's node keys are in its read
//! set) and is read again: an entry for a value the node no longer holds
//! cannot land.

use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::graph::node::{NodeId, NodeRecord, decode_node_key, decode_temporal_node_key};
use coordinode_core::graph::types::Value;
use coordinode_core::index::derive::EntryOwner;
use coordinode_core::schema::label_id::LabelId;
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_modality::{IndexStore as _, LocalNodeStore, NodeStore, StoreError};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::pending::NodeScan;
use coordinode_storage::engine::transaction::{CommitError, Transaction};

use super::definition::IndexDefinition;
use super::registry::{IndexWriteError, UniqueViolation, record_lookup, stage_node_entry};

/// Nodes read per page, and so the most entries one page's transaction
/// commits.
const PAGE: usize = 512;

/// Conflicts one page may meet in a row before the backfill gives up. Each
/// one means a writer changed a node of the page while it was being read.
const MAX_PAGE_CONFLICTS: u32 = 64;

/// How often the backfill looks whether the transactions opened before the
/// index have ended.
const OLDER_TRANSACTIONS_POLL: std::time::Duration = std::time::Duration::from_millis(5);

/// The longest a backfill waits for older transactions before it looks
/// whether its process is closing.
const STOP_SLICE: std::time::Duration = std::time::Duration::from_millis(50);

/// Wait up to `wait` for every transaction open now to end: after it, a row
/// written by one opened earlier is in the store, and a later one saw what
/// was published before the call. Checked in slices against `stop`, so a
/// closing process is not held for the whole wait.
///
/// # Errors
///
/// [`BackfillError::Stopped`] once `stop` is set;
/// [`BackfillError::OlderTransactions`] when some are still open at the end.
pub(crate) fn await_older_transactions(
    engine: &StorageEngine,
    wait: std::time::Duration,
    stop: Option<&core::sync::atomic::AtomicBool>,
) -> Result<(), BackfillError> {
    let boundary = engine.snapshot_boundary();
    let deadline = std::time::Instant::now() + wait;
    loop {
        if stop.is_some_and(|s| s.load(core::sync::atomic::Ordering::Acquire)) {
            return Err(BackfillError::Stopped);
        }
        // Past the deadline the time left is none, not negative.
        let slice = deadline
            .saturating_duration_since(std::time::Instant::now())
            .min(STOP_SLICE);
        match engine.await_transactions_through(boundary, OLDER_TRANSACTIONS_POLL, slice) {
            Ok(()) => return Ok(()),
            Err(open) if std::time::Instant::now() >= deadline => {
                return Err(BackfillError::OlderTransactions(open));
            }
            Err(_) => {}
        }
    }
}

/// The stop a backfill run without one waits on: never set.
static NEVER_STOPPED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Why a backfill stopped.
#[derive(Debug, thiserror::Error)]
pub enum BackfillError {
    /// Two stored nodes hold one value of a unique index: the data breaks
    /// the constraint the index would enforce.
    #[error(transparent)]
    Duplicate(#[from] UniqueViolation),
    /// Reading nodes or staging entries failed.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// A page's commit failed for a reason retrying does not cure.
    #[error("index backfill commit: {0}")]
    Commit(CommitError),
    /// Writers kept changing the nodes of one page.
    #[error("index backfill kept conflicting with concurrent writes")]
    Contended,
    /// Transactions that opened before the index existed did not end in
    /// time; they may still write nodes without its entries.
    #[error(
        "{0} transactions opened before the index was created are still open; \
         retry once they have ended"
    )]
    OlderTransactions(usize),
    /// A commit admitted before the index could be maintained, whose effects
    /// the build cannot prove it does not read, was still in flight at the
    /// end of the wait: the pages would read below it.
    #[error(
        "a commit admitted before the index was created is still in flight; \
         retry once it has landed"
    )]
    EarlierCommitInFlight,
    /// The definition being built was dropped or moved to another
    /// generation meanwhile: this build's generation is no longer the one
    /// to fill, and it writes nothing more into it.
    #[error("the index definition changed while it was being built")]
    Superseded,
    /// A duplicate the build may repair could not be: its value is not a
    /// string, no free value was found, or the repair statement failed.
    #[error("the build could not repair a duplicate: {0}")]
    Repair(String),
    /// The process running the backfill is closing: it stopped between
    /// pages, leaving the build to whoever opens the storage next.
    #[error("the index backfill stopped because its process is closing")]
    Stopped,
    /// One node's or entry's maintenance needs more memory than a page of
    /// maintenance may take, so not even a page of one fits. Nothing of the
    /// page was committed; the work stays to be done.
    #[error("index maintenance needs more memory than a page may take: {0}")]
    Budget(coordinode_core::budget::BudgetStop),
}

impl From<coordinode_core::budget::BudgetStop> for BackfillError {
    fn from(stop: coordinode_core::budget::BudgetStop) -> Self {
        Self::Budget(stop)
    }
}

impl BackfillError {
    /// The budget refusal behind this error, when that is what it is: a
    /// page whose maintenance did not fit its memory.
    pub(crate) fn budget_stop(&self) -> Option<coordinode_core::budget::BudgetStop> {
        match self {
            Self::Budget(stop) | Self::Store(StoreError::Budget(stop)) => Some(*stop),
            Self::Store(StoreError::Storage(coordinode_storage::error::StorageError::Budget(
                stop,
            ))) => Some(*stop),
            _ => None,
        }
    }

    /// The refusal a build or certification record keeps typed, when this
    /// error is one: values an index cannot hold, or a page that does not
    /// fit its memory.
    pub(crate) fn cause(&self) -> Option<coordinode_modality::FailureCause> {
        use coordinode_modality::FailureCause;
        match self {
            Self::Store(StoreError::IndexEntry(entry))
            | Self::Store(StoreError::Storage(
                coordinode_storage::error::StorageError::IndexEntry(entry),
            )) => Some(FailureCause::IndexEntry(*entry)),
            _ => self.budget_stop().map(FailureCause::Budget),
        }
    }
}

impl From<IndexWriteError> for BackfillError {
    fn from(e: IndexWriteError) -> Self {
        match e {
            IndexWriteError::Unique(v) => Self::Duplicate(v),
            IndexWriteError::Store(s) => Self::Store(s),
        }
    }
}

/// Where a backfill reads and how it opens its transactions.
pub struct Backfill<'a> {
    /// The storage engine.
    pub engine: &'a StorageEngine,
    /// The timestamp oracle; `None` for a direct-mode engine.
    pub oracle: Option<&'a TimestampOracle>,
    /// Resolves property names to the field ids records are keyed by.
    pub interner: &'a FieldInterner,
    /// The shard whose nodes are indexed.
    pub shard_id: u16,
    /// Whether the definition built has a stored record each page is bound
    /// to: a page commits only while that record is still the definition
    /// built, so a page of a build whose index was dropped or recreated
    /// meanwhile writes nothing. `false` for a definition without one.
    pub bind_definition: bool,
    /// How long the backfill waits for the transactions opened before the
    /// index was registered.
    pub older_transactions_wait: std::time::Duration,
    /// Told where the backfill stands: waiting for older transactions,
    /// then the entries committed so far after every page.
    pub progress: Option<&'a dyn Fn(BackfillProgress)>,
    /// Told, after every committed page, the last node key of the shard the
    /// backfill has committed entries through.
    pub covered: Option<CoveredThrough<'a>>,
    /// How a stored duplicate is repaired, when the build may repair one:
    /// the page holding it does not commit, the repair runs, and the page is
    /// read again. `None` fails the backfill on the first duplicate.
    pub repair: Option<DuplicateRepairer<'a>>,
    /// Set when the process is closing: the backfill stops before its next
    /// page or wait slice with [`BackfillError::Stopped`].
    pub stop: Option<&'a core::sync::atomic::AtomicBool>,
    /// Bytes one page may hold: the rows it reads and the writes it stages,
    /// the index entries' expansions among them.
    pub page_bytes: u64,
}

/// What a backfill does about a stored node whose value of a unique index
/// another node holds.
#[derive(Clone, Copy)]
pub struct DuplicateRepairer<'a> {
    /// The property the repair changes.
    pub property: &'a str,
    /// Repair node `node`, whose value of `property` is the one given, or
    /// find that a writer changed it meanwhile; the page is read again
    /// either way.
    pub run: RepairNode<'a>,
}

/// What a backfill calls to repair one node: the node and its value of the
/// repaired property.
pub type RepairNode<'a> = &'a dyn Fn(NodeId, Option<&Value>) -> Result<(), BackfillError>;

/// Repairs one page may need before it commits: each one ends a duplicate
/// the page met, so a page meets at most one per node it holds.
const MAX_PAGE_REPAIRS: usize = PAGE;

/// What a backfill tells the key it has committed entries through.
pub type CoveredThrough<'a> = &'a dyn Fn(&[u8]);

/// Where a running backfill stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackfillProgress {
    /// Waiting for the transactions opened before the index existed to end.
    AwaitingOlderTransactions,
    /// Scanning; the entries committed so far.
    Indexed(u64),
}

/// How long a backfill waits for the transactions opened before its index
/// by default.
pub const DEFAULT_OLDER_TRANSACTIONS_WAIT: std::time::Duration = std::time::Duration::from_secs(60);

impl<'a> Backfill<'a> {
    /// Stage the label postings of the ordinary nodes of `rows`, one page of
    /// the shard, in the label lookup `index`, appending the node keys read
    /// to `read`; returns the postings staged. Every row's labels are staged
    /// whole, a row written since the index was registered too: its writer
    /// staged only the labels it changed. The page commits only while the
    /// rows it read are unchanged. `memberships` judges the labels a node
    /// carries under the facts in force and under the candidate.
    fn stage_page_labels(
        &self,
        txn: &mut Transaction<'a>,
        index: &IndexDefinition,
        rows: &[(Vec<u8>, Vec<u8>)],
        read: &mut Vec<Vec<u8>>,
        (membership, candidate_membership): (
            &mut crate::index::membership::CatalogMembership<'_>,
            &mut crate::index::membership::CatalogMembership<'_>,
        ),
    ) -> Result<u64, BackfillError> {
        let store = coordinode_modality::LocalIndexStore::new(self.engine);
        let mut staged = 0u64;
        for (key, bytes) in rows {
            // A version of a temporal node gives the node every label it
            // holds: its history keeps them.
            let Some(node) = decode_node_key(key)
                .map(|(_, id)| id)
                .or_else(|| decode_temporal_node_key(key).map(|(_, id, _)| id))
            else {
                continue;
            };
            let stored =
                NodeRecord::labels_from_msgpack(bytes).map_err(|e| StoreError::Decode {
                    kind: "node labels",
                    message: format!("node {}: {e}", node.as_raw()),
                })?;
            // The lookup holds every label a node carries, its type's
            // implied ones included; under the candidate too while a change
            // of what a type implies is proved.
            let carried: smallvec::SmallVec<[LabelId; 8]> =
                membership.of_stored(&stored)?.iter().collect();
            let candidate: Option<smallvec::SmallVec<[LabelId; 8]>> = if index.has_proposed() {
                Some(candidate_membership.of_stored(&stored)?.iter().collect())
            } else {
                None
            };
            store.stage_label_postings_txn(
                txn,
                index,
                self.shard_id,
                node,
                coordinode_modality::LabelMembership::settled(&[]),
                coordinode_modality::LabelMembership {
                    in_force: &carried,
                    candidate: candidate.as_deref().unwrap_or(&carried),
                },
            )?;
            // One posting per label held; a node holds few labels.
            staged += carried.len() as u64;
            read.push(key.clone());
        }
        Ok(staged)
    }

    /// Wait for the commits of this namespace in flight at or below
    /// `snapshot`, a page's snapshot that stood below a write of the
    /// definition the build reads, so the next page's snapshot reaches past
    /// them: within the wait the backfill takes for older transactions,
    /// stopping when the process closes. A page read on a snapshot that is
    /// not held below anything goes on at once.
    ///
    /// `deadline` is the one wait of a page that lags: set at its first lag
    /// and cleared by the caller once a page commits.
    fn await_view_past(
        &self,
        snapshot: Option<u64>,
        scan: NodeScan<'_>,
        deadline: &mut Option<std::time::Instant>,
    ) -> Result<(), BackfillError> {
        use coordinode_storage::engine::pending::AwaitEnd;
        // A transaction straight on the engine reads the latest: it lags
        // nothing.
        let Some(snapshot) = snapshot else {
            return Ok(());
        };
        let until = *deadline
            .get_or_insert_with(|| std::time::Instant::now() + self.older_transactions_wait);
        match self.engine.pending_commits().await_scan_complete_at(
            snapshot,
            self.engine.view_scope(),
            scan,
            until,
            self.stop.unwrap_or(&NEVER_STOPPED),
        ) {
            Ok(()) => Ok(()),
            Err(AwaitEnd::Stopped) => Err(BackfillError::Stopped),
            Err(AwaitEnd::TimedOut(_)) => Err(BackfillError::Contended),
        }
    }

    /// Wait until every commit of this namespace at or below `boundary` that
    /// `scan` cannot prove changes nothing it reads has landed, until
    /// `deadline`, ending when the process closes. One still in flight then
    /// is work admitted before the index could be maintained that the pages
    /// would read below.
    fn await_landed_through(
        &self,
        boundary: u64,
        scan: NodeScan<'_>,
        deadline: std::time::Instant,
    ) -> Result<(), BackfillError> {
        use coordinode_storage::engine::pending::AwaitEnd;
        match self.engine.pending_commits().await_scan_complete_at(
            boundary,
            self.engine.view_scope(),
            scan,
            deadline,
            self.stop.unwrap_or(&NEVER_STOPPED),
        ) {
            Ok(()) => Ok(()),
            Err(AwaitEnd::Stopped) => Err(BackfillError::Stopped),
            Err(AwaitEnd::TimedOut(_)) => Err(BackfillError::EarlierCommitInFlight),
        }
    }

    /// [`BackfillError::Stopped`] once the process is closing.
    fn check_stop(&self) -> Result<(), BackfillError> {
        match self.stop {
            Some(stop) if stop.load(core::sync::atomic::Ordering::Acquire) => {
                Err(BackfillError::Stopped)
            }
            _ => Ok(()),
        }
    }

    /// Stage and commit the entries of every stored node of `index`'s label,
    /// committing each page through `commit`. Returns the number of entries
    /// staged: one per node, and one per version of a temporal node.
    /// Call once `index` is registered with the writers.
    ///
    /// # Errors
    ///
    /// See [`BackfillError`]. Pages committed before the error stay; the
    /// caller that abandons the index clears them.
    pub fn run(
        &self,
        index: &IndexDefinition,
        commit: &mut dyn FnMut(&mut Transaction<'a>) -> Result<(), CommitError>,
    ) -> Result<u64, BackfillError> {
        let report = |p| {
            if let Some(progress) = self.progress {
                progress(p);
            }
        };
        // What the pages read: this namespace's node rows of the shard. A
        // commit in flight whose one write is a node row outside them changes
        // nothing a page reads, nor the catalog it reads beside them; every
        // other commit is waited for and read above, by one rule for the
        // snapshots and the waits.
        let nodes = LocalNodeStore;
        let prefix = nodes.shard_scan_prefix(self.shard_id);
        let node_trees = [
            self.engine.tree_id(Partition::Node),
            self.engine.tree_id(Partition::NodeHistory),
        ];
        let scan = NodeScan {
            trees: &node_trees,
            prefix: Some(&prefix),
        };
        report(BackfillProgress::AwaitingOlderTransactions);
        // One wait for both: the older transactions, then the commits they
        // left in flight.
        let deadline = std::time::Instant::now() + self.older_transactions_wait;
        await_older_transactions(self.engine, self.older_transactions_wait, self.stop)?;
        // Every transaction opened before the index was registered has ended,
        // so work admitted from the clock read now on maintains the index
        // itself. Work admitted before may still be in flight without a
        // transaction of its own, a log entry landing on its own, which no
        // writer maintains the index for: the pages read only once every such
        // commit at or below that clock has landed, so their snapshots hold
        // all of it.
        self.await_landed_through(self.engine.snapshot_boundary(), scan, deadline)?;
        report(BackfillProgress::Indexed(0));
        let mut start_after: Option<Vec<u8>> = None;
        let mut indexed = 0u64;
        let mut conflicts = 0u32;
        let mut page_repairs = 0usize;
        // The definition the pages are built under: `index` as taken, then
        // each version of it a change of what a type implies writes, its
        // parts with it; and the version the pages bind to.
        let store = coordinode_modality::LocalIndexStore::new(self.engine);
        let mut current = std::borrow::Cow::Borrowed(index);
        let mut bound: Option<u64> = None;
        // The end of the wait a page lagging the definition's write takes,
        // from its first lag until a page commits.
        let mut lag_deadline: Option<std::time::Instant> = None;
        // What each type implies under the facts in force and under the
        // candidates, compiled at the snapshot of the page that first read
        // the definition's current condition, and kept while that condition
        // stands: the page binds to it, so a change put in force after that
        // snapshot moves the definition and refuses the page.
        let mut compiled: Option<(
            crate::index::membership::CatalogMembership<'_>,
            crate::index::membership::CatalogMembership<'_>,
            Option<LabelId>,
        )> = None;
        // Rows one page reads: halved while a page does not fit its bytes,
        // grown back towards the full page once one does.
        let mut size = PAGE;
        loop {
            self.check_stop()?;
            let mut txn = match self.oracle {
                Some(oracle) => {
                    Transaction::begin_for_scan(self.engine, Some(oracle), oracle.next(), scan)
                }
                None => Transaction::new(self.engine, None, Timestamp::ZERO, None),
            };
            let snapshot = txn.snapshot();
            if self.bind_definition {
                // Read for each page, as the page's own snapshot sees it,
                // with the condition of that write: a change of what a type
                // implies moves the index's entries between its parts and
                // writes it anew, and the pages from here place their
                // entries as it does. A definition written back to the same
                // value has another condition, and is a new representation.
                let read = match snapshot {
                    Some(at) => store.definition_versioned_at(at, index.id)?,
                    // A transaction straight on the engine reads the latest.
                    None => store.definition_versioned(index.id)?,
                };
                match read.filter(|(stored, _)| index.same_except_parts(stored)) {
                    Some((stored, version)) => {
                        if bound != Some(version) {
                            compiled = None;
                            current = std::borrow::Cow::Owned(stored);
                            bound = Some(version);
                        }
                    }
                    // Not this build's definition at the page's snapshot,
                    // but this build's now: the snapshot stands below a
                    // commit of this namespace still in flight, which wrote
                    // it. That commit is waited for, as the snapshot would
                    // have waited for it, and the same page is read again;
                    // nothing of the page moves meanwhile.
                    None if store
                        .definition_versioned(index.id)?
                        .is_some_and(|(stored, _)| index.same_except_parts(&stored)) =>
                    {
                        drop(txn);
                        self.await_view_past(snapshot, scan, &mut lag_deadline)?;
                        continue;
                    }
                    None => return Err(BackfillError::Superseded),
                }
            }
            let (membership, candidate_membership, label) = match &mut compiled {
                Some(compiled) => compiled,
                none => {
                    let (mut membership, candidates) = match snapshot {
                        Some(at) => (
                            crate::index::membership::CatalogMembership::at(self.engine, at),
                            crate::index::membership::CatalogMembership::candidates_at(
                                self.engine,
                                at,
                            ),
                        ),
                        None => (
                            crate::index::membership::CatalogMembership::current(self.engine),
                            crate::index::membership::CatalogMembership::candidates(self.engine),
                        ),
                    };
                    // The identity the index's label is bound to; a label
                    // without one is carried by no node yet.
                    let label = membership.label_id(&index.label)?;
                    none.insert((membership, candidates, label))
                }
            };
            // One budget per page: the cursor the pass carries, then what
            // the page reads and stages, each before the memory is taken.
            let page_budget = crate::index::reconcile::page_budget(
                self.page_bytes,
                start_after.as_ref().map_or(0, Vec::capacity),
            )?;
            txn.charge_writes_to(Some(page_budget));
            match self.page(
                &mut txn,
                (&current, bound),
                (&prefix, start_after.as_deref(), size),
                *label,
                (membership, candidate_membership),
            ) {
                Err(e) if e.budget_stop().is_some() => {
                    // Nothing of the page is committed; fewer rows may fit.
                    match size.checked_div(2).filter(|half| *half > 0) {
                        Some(half) => {
                            size = half;
                            continue;
                        }
                        None => return Err(e),
                    }
                }
                Err(e) => return Err(e),
                Ok(Page::Repair(node, value)) => {
                    drop(txn);
                    page_repairs += 1;
                    if page_repairs > MAX_PAGE_REPAIRS {
                        return Err(BackfillError::Contended);
                    }
                    if let Some(repair) = self.repair {
                        (repair.run)(node, value.as_ref())?;
                    }
                    continue;
                }
                Ok(Page::Staged {
                    staged,
                    read,
                    last_key,
                    exhausted,
                }) => {
                    page_repairs = 0;
                    // The page's entries hold only if the rows they came from
                    // are still the rows it read when the page commits.
                    let unchanged = nodes.condition_unchanged(&mut txn, &read)?;
                    let committed = if unchanged {
                        match commit(&mut txn) {
                            Ok(()) => true,
                            Err(
                                CommitError::Conflict(_) | CommitError::RevisionMismatch { .. },
                            ) => {
                                // A conflict over the page's nodes, or a new
                                // version of the definition, is read again;
                                // a definition that became another index is
                                // not this build's any more.
                                if self.bind_definition {
                                    match store.definition_versioned(index.id)? {
                                        Some((stored, version))
                                            if index.same_except_parts(&stored) =>
                                        {
                                            // Written anew past the version the
                                            // page's snapshot showed: the next
                                            // page's snapshot is to reach it.
                                            if bound != Some(version) {
                                                drop(txn);
                                                self.await_view_past(
                                                    snapshot,
                                                    scan,
                                                    &mut lag_deadline,
                                                )?;
                                                continue;
                                            }
                                        }
                                        _ => return Err(BackfillError::Superseded),
                                    }
                                }
                                false
                            }
                            Err(e) => return Err(BackfillError::Commit(e)),
                        }
                    } else {
                        false
                    };
                    if !committed {
                        conflicts += 1;
                        if conflicts > MAX_PAGE_CONFLICTS {
                            return Err(BackfillError::Contended);
                        }
                        continue;
                    }
                    indexed += staged;
                    report(BackfillProgress::Indexed(indexed));
                    if let (Some(covered), Some(last)) = (self.covered, last_key.as_deref()) {
                        covered(last);
                    }
                    conflicts = 0;
                    lag_deadline = None;
                    if exhausted {
                        return Ok(indexed);
                    }
                    start_after = last_key;
                    size = (size * 2).min(PAGE);
                }
            }
        }
    }

    /// Read one page of at most `size` rows of the shard after `start_after`
    /// under `prefix` and stage its entries in `txn` as `index` places them,
    /// bound to its record at `version` when it has one, or name the
    /// duplicate the build may repair before the page commits.
    #[allow(clippy::too_many_arguments)]
    fn page(
        &self,
        txn: &mut Transaction<'a>,
        (index, version): (&IndexDefinition, Option<u64>),
        (prefix, start_after, size): (&[u8], Option<&[u8]>, usize),
        label: Option<LabelId>,
        (membership, candidate_membership): (
            &mut crate::index::membership::CatalogMembership<'_>,
            &mut crate::index::membership::CatalogMembership<'_>,
        ),
    ) -> Result<Page, BackfillError> {
        let nodes = LocalNodeStore;
        if let Some(version) = version {
            // The page commits only while the definition its entries are
            // placed under is still the one stored.
            txn.bind_index_condition(&index.schema_key(), Some(version))
                .map_err(StoreError::from)?;
        }
        let page = nodes.prefix_scan_paged_tracked(txn, prefix, start_after, size)?;
        let mut claims = Vec::new();
        let mut read = Vec::with_capacity(page.rows.len());
        let mut staged = 0u64;
        if index.index_type == super::definition::IndexType::Labels {
            staged = self.stage_page_labels(
                txn,
                index,
                &page.rows,
                &mut read,
                (membership, candidate_membership),
            )?;
        }
        for (key, bytes) in &page.rows {
            if index.index_type == super::definition::IndexType::Labels {
                break;
            }
            let Some(owner) = stored_owner(key) else {
                continue;
            };
            let record = decode_record(bytes)?;
            // An index covers every node carrying its label, its type's
            // implied ones included.
            let Some(label) = label else {
                continue;
            };
            let lookup = record_lookup(&record, self.interner);
            let field_of = |name: &str| self.interner.lookup(name);
            let staging = if index.selection.is_empty() {
                // No change of what a type implies stands over the index:
                // a carrier's entry is its own generation's.
                if !membership.carries(&record, label)? {
                    continue;
                }
                stage_node_entry(
                    self.engine,
                    txn,
                    self.shard_id,
                    index,
                    owner,
                    &lookup,
                    &field_of,
                    &mut claims,
                )
            } else {
                // A change stands over it: the entry is placed where each
                // interpretation that holds the node reads it, and cleared
                // from the parts that do not, as a writer and the change's
                // reconciliation place it, so a page read before the change
                // moved the node does not put back what the move took out.
                let carried = super::registry::Carried {
                    in_force: membership.carries(&record, label)?,
                    candidate: candidate_membership.carries(&record, label)?,
                };
                if !carried.in_force && !carried.candidate {
                    continue;
                }
                super::registry::place_entry(
                    self.engine,
                    txn,
                    self.shard_id,
                    index,
                    carried,
                    owner,
                    &lookup,
                    &field_of,
                )
            };
            match staging {
                Ok(true) => staged += 1,
                Ok(false) => {}
                // A duplicate the build may repair: the page commits nothing,
                // the node is repaired in a transaction of its own, and the
                // page is read again over the repaired data.
                Err(IndexWriteError::Unique(_)) if self.repair.is_some() => {
                    let property = self.repair.map_or("", |r| r.property);
                    return Ok(Page::Repair(
                        NodeId::from_raw(owner.node_id),
                        lookup(property),
                    ));
                }
                Err(e) => return Err(e.into()),
            }
            read.push(key.clone());
        }
        Ok(Page::Staged {
            staged,
            read,
            last_key: page.last_key,
            exhausted: page.exhausted,
        })
    }
}

/// What one page of a backfill came to before it commits.
enum Page {
    /// Its entries are staged: how many, the node keys read, where it ended
    /// and whether the shard is read through.
    Staged {
        staged: u64,
        read: Vec<Vec<u8>>,
        last_key: Option<Vec<u8>>,
        exhausted: bool,
    },
    /// A stored node holds a unique value another holds, to repair first:
    /// the node and its value of the repaired property.
    Repair(NodeId, Option<Value>),
}

/// The owner of the index entries of the stored node row under `key`: the
/// node, or for a temporal node the version the key names, as its writers
/// stage an entry for each version they write. `None` for a key that is not
/// a node row.
fn stored_owner(key: &[u8]) -> Option<EntryOwner> {
    match decode_node_key(key) {
        Some((_, node_id)) => Some(EntryOwner::node(node_id.as_raw())),
        None => decode_temporal_node_key(key)
            .map(|(_, node_id, valid_from)| EntryOwner::version(node_id.as_raw(), valid_from)),
    }
}

/// A stored node row's record.
fn decode_record(bytes: &[u8]) -> Result<NodeRecord, StoreError> {
    NodeRecord::from_msgpack(bytes).map_err(|e| StoreError::Decode {
        kind: "node record",
        message: e.to_string(),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
