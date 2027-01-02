//! Reconciliation of the label lookup and the declared indexes for a change
//! of what a type implies.
//!
//! The change is published with a gained and a retired part for every label
//! whose carriers it moves, in the lookup and in every B-tree index on such
//! a label. From that commit every writer places what it writes by both
//! interpretations; a writer still holding an index as it was is refused at
//! its commit, since the publication moved the definition it is bound to.
//! What is left is the nodes stored before: each is read a page at a time
//! and its postings and entries placed as a writer would, a carrier the
//! change removes moving from the index's own entries to the retired part
//! and one it adds written into the gained part. Placement is idempotent, so
//! a node a writer already placed is placed again unchanged.
//!
//! A page commits only while its rows are the rows it read and every index
//! definition it placed under is the one it read, so a node changed or a
//! change concluded meanwhile is read again or ends the pass. A unique value
//! two carriers hold under the candidate ends it too: the candidate cannot
//! be put in force over them.

use coordinode_core::budget::{BudgetStop, MemoryCharge, QueryBudget};
use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::graph::node::{NodeId, NodeRecord, decode_node_key, decode_temporal_node_key};
use coordinode_core::index::derive::EntryOwner;
use coordinode_core::schema::label_id::LabelId;
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_modality::{
    GenerationId, IndexDefinition, IndexStore as _, IndexType, LabelMembership, LocalIndexStore,
    LocalNodeStore, NodeStore, PartRole, PartState, SelectionPart, StoreError,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::pending::NodeScan;
use coordinode_storage::engine::transaction::{CommitError, Transaction};

use super::build::{BackfillError, Landing, PagePace, check_stop, landed, landing};
use super::membership::CatalogMembership;
use super::registry::{Carried, place_entry, record_lookup};

mod turns;
pub(crate) use turns::FoldTurns;
pub use turns::FoldsHeld;

/// A page's budget of `bytes`, holding first the `held` bytes the pass
/// carries into it from the pages before. Nothing of the page exists before
/// this returns, so a page that cannot hold what the pass carries is refused
/// before it reads anything.
///
/// # Errors
///
/// The budget's refusal of `held`.
pub(crate) fn page_budget(
    bytes: u64,
    held: usize,
) -> Result<std::sync::Arc<QueryBudget>, BudgetStop> {
    let budget = std::sync::Arc::new(QueryBudget::new(bytes));
    charge(&budget, held)?;
    Ok(budget)
}

/// Where a reconciliation reads and how it opens its transactions.
pub(crate) struct Reconcile<'a> {
    /// The storage engine.
    pub engine: &'a StorageEngine,
    /// The timestamp oracle; `None` for a direct-mode engine.
    pub oracle: Option<&'a TimestampOracle>,
    /// Resolves property names to the field ids records are keyed by.
    pub interner: &'a FieldInterner,
    /// The shard whose nodes are placed.
    pub shard_id: u16,
    /// The certification whose parts are filled.
    pub operation: GenerationId,
    /// Stored node rows one commit reads (at least one).
    pub page: usize,
    /// Bytes one commit may hold: the rows it reads, the writes it stages
    /// and the label scratch it grows.
    pub page_bytes: u64,
    /// The longest a page whose snapshot stands below the definitions it
    /// places under waits for the commits holding it there.
    pub lag_wait: std::time::Duration,
    /// Set when the process is closing.
    pub stop: Option<&'a core::sync::atomic::AtomicBool>,
}

/// After `error`, which left nothing of the page committed: halve the page
/// when it did not fit its memory, to be tried again from the same row.
///
/// # Errors
///
/// The budget's refusal of a page of a single row, which nothing smaller can
/// hold; any other `error` as it is.
fn retry_smaller(pace: &mut PagePace, error: BackfillError) -> Result<(), BackfillError> {
    match error.budget_stop() {
        Some(_) if pace.shrink() => Ok(()),
        Some(stop) => Err(BackfillError::Budget(stop)),
        None => Err(error),
    }
}

/// Charge `budget` for `bytes` of memory about to be kept for the page.
fn charge(budget: &QueryBudget, bytes: usize) -> Result<(), BudgetStop> {
    // Bytes of memory: fits in u64.
    budget.reserve(bytes as u64)?.keep_until_query_ends();
    Ok(())
}

/// The refusal of a row of `owner`'s node that does not decode.
fn undecodable(owner: EntryOwner) -> impl Fn(rmp_serde::decode::Error) -> StoreError {
    move |e| StoreError::Decode {
        kind: "node record",
        message: format!("node {}: {e}", owner.node_id),
    }
}

/// Make room in `labels` for `wanted` labels, charging `budget` the bytes
/// its capacity is about to grow by, before it grows, and adding them to
/// `held`. Emptied first, so the room asked for is `wanted` itself.
fn reserve_labels(
    labels: &mut Vec<LabelId>,
    wanted: usize,
    budget: &QueryBudget,
    held: &mut usize,
) -> Result<(), BudgetStop> {
    labels.clear();
    if let Some(more) = wanted.checked_sub(labels.capacity()).filter(|m| *m > 0) {
        let bytes = more * core::mem::size_of::<LabelId>();
        charge(budget, bytes)?;
        labels.reserve_exact(wanted);
        *held += bytes;
    }
    Ok(())
}

/// The labels one node carries under each interpretation, reused from node
/// to node: they grow to the widest closure once and allocate nothing after.
#[derive(Default)]
struct CarriedLabels {
    in_force: Vec<LabelId>,
    candidate: Vec<LabelId>,
    /// The bytes both keep. They count against every page they outlive,
    /// charged into each page's budget before the page takes anything, and
    /// every growth is charged before it happens.
    held: usize,
}

impl CarriedLabels {
    /// Take the labels of the node row `bytes` of `owner` as the facts in
    /// force and the candidates judge them.
    fn read(
        &mut self,
        owner: EntryOwner,
        bytes: &[u8],
        (in_force, candidate): (&mut CatalogMembership<'_>, &mut CatalogMembership<'_>),
        budget: &QueryBudget,
    ) -> Result<(), BackfillError> {
        // The decoded labels live for this call only.
        let stored_len = NodeRecord::labels_len_from_msgpack(bytes).map_err(undecodable(owner))?;
        let _stored_held = budget.reserve((stored_len * core::mem::size_of::<LabelId>()) as u64)?;
        let stored = NodeRecord::labels_from_msgpack(bytes).map_err(undecodable(owner))?;
        let carried = in_force.of_stored(&stored)?;
        reserve_labels(&mut self.in_force, carried.len(), budget, &mut self.held)?;
        self.in_force.extend(carried.iter());
        let carried = candidate.of_stored(&stored)?;
        reserve_labels(&mut self.candidate, carried.len(), budget, &mut self.held)?;
        self.candidate.extend(carried.iter());
        Ok(())
    }

    /// Whether both interpretations give the node the same labels.
    fn agree(&self) -> bool {
        self.in_force.len() == self.candidate.len()
            && self.in_force.iter().all(|l| self.candidate.contains(l))
    }

    /// Whether the node carries `label` under each interpretation.
    fn carried(&self, label: LabelId) -> Carried {
        Carried {
            in_force: self.in_force.contains(&label),
            candidate: self.candidate.contains(&label),
        }
    }
}

/// The properties the B-tree indexes a page places read: only they are
/// decoded from a record.
struct Projection<'p> {
    names: Vec<&'p str>,
    fields: Vec<u32>,
}

impl<'p> Projection<'p> {
    /// The properties of the B-tree indexes of `placing`.
    fn of(
        placing: &'p [Placing],
        interner: &FieldInterner,
        budget: &QueryBudget,
    ) -> Result<Self, BudgetStop> {
        let btree = || {
            placing
                .iter()
                .map(|p| &p.def)
                .filter(|def| def.index_type == IndexType::BTree)
        };
        let wanted = btree()
            .map(|def| def.properties.len() + usize::from(def.filter.is_some()))
            .sum::<usize>();
        charge(
            budget,
            wanted * (core::mem::size_of::<&str>() + core::mem::size_of::<u32>()),
        )?;
        let mut names: Vec<&str> = Vec::with_capacity(wanted);
        for def in btree() {
            names.extend(def.properties.iter().map(String::as_str));
            names.extend(def.filter.as_ref().map(|f| f.property()));
        }
        let mut fields: Vec<u32> = Vec::with_capacity(wanted);
        fields.extend(names.iter().filter_map(|n| interner.lookup(n)));
        Ok(Self { names, fields })
    }

    /// These properties of the node row `bytes` of `owner`, with the charge
    /// for them. The record, the values an entry clones from it and the key
    /// it encodes them into live as long as the charge is kept: each is at
    /// most the projection's bound.
    fn read<'b>(
        &self,
        owner: EntryOwner,
        bytes: &[u8],
        budget: &'b QueryBudget,
    ) -> Result<(NodeRecord, MemoryCharge<'b>), BackfillError> {
        let bound = NodeRecord::projection_bound(bytes, &self.fields, &self.names)
            .map_err(undecodable(owner))?;
        let held = budget.reserve(3 * bound as u64)?;
        let record = NodeRecord::project_from_msgpack(bytes, &self.fields, &self.names)
            .map_err(undecodable(owner))?;
        Ok((record, held))
    }
}

/// An index with parts of the certification, as one page reads it.
struct Placing {
    def: IndexDefinition,
    /// The label a B-tree index's parts are kept for: its own. The label
    /// lookup keeps parts for every label the certification changes, and
    /// places a node's postings for all of them at once.
    label: LabelId,
}

/// The definitions one page places under, as its snapshot holds them.
enum PageDefinitions {
    /// Every one of them, bound to its record.
    Placing(Vec<Placing>),
    /// The snapshot stands below a commit that wrote one: waited for.
    Lags,
    /// One moved since the listing: read again.
    Moved,
}

/// What one page staged.
struct StagedPage {
    /// The keys of the node rows placed, which the commit is conditioned on.
    read: Vec<Vec<u8>>,
    /// The nodes placed.
    placed: u64,
    /// Whether no row follows the page.
    exhausted: bool,
    /// The last key the page read.
    last_key: Option<Vec<u8>>,
}

impl Reconcile<'_> {
    /// Wait for the commits a page of `scan` at `view` stays below, so the
    /// next page's snapshot holds what they write: within
    /// [`Self::lag_wait`] from the first lag until a page commits
    /// (`deadline`), ending when the process closes. Returns whether there
    /// was one to wait for.
    fn await_view_past(
        &self,
        view: u64,
        scan: NodeScan<'_>,
        deadline: &mut Option<std::time::Instant>,
    ) -> Result<bool, BackfillError> {
        let until = *deadline.get_or_insert_with(|| std::time::Instant::now() + self.lag_wait);
        await_landed(self.engine, view, scan, Some(until), self.stop)
    }

    /// Place the postings and entries of every stored node of the shard
    /// whose labels the two interpretations disagree on, committing each
    /// page through `commit`. Returns the nodes placed.
    ///
    /// # Errors
    ///
    /// [`BackfillError::Superseded`] once no index carries the
    /// certification's parts as proposed (concluded or cancelled
    /// meanwhile); [`BackfillError::Duplicate`] for a unique value two
    /// carriers hold under the candidate; otherwise as a backfill.
    pub(crate) fn run(
        &self,
        commit: &mut dyn FnMut(&mut Transaction<'_>) -> Result<(), CommitError>,
    ) -> Result<u64, BackfillError> {
        let prefix = LocalNodeStore.shard_scan_prefix(self.shard_id);
        let mut start_after: Option<Vec<u8>> = None;
        let mut placed = 0u64;
        // Whether a page found parts of the certification to place into.
        let mut proposed_any = false;
        let mut pace = PagePace::new(self.page);
        let mut labels = CarriedLabels::default();
        // What the pages read of the node rows: the shard's. A commit in
        // flight whose one write is a node row outside them changes nothing a
        // page reads, nor the catalog it judges them by; every other one is
        // read above or waited for, as a build's pages do.
        let node_trees = LocalNodeStore::row_trees(self.engine);
        let scan = NodeScan {
            trees: &node_trees,
            prefix: Some(&prefix),
        };
        // The end of the wait a page lagging its definitions takes, from its
        // first lag until a page commits.
        let mut lag_deadline: Option<std::time::Instant> = None;
        loop {
            check_stop(self.stop)?;
            // Both arms read at a pinned snapshot: the page's nodes and the
            // catalog it judges them by are read at it.
            let mut txn = match self.oracle {
                Some(oracle) => {
                    Transaction::begin_for_scan(self.engine, Some(oracle), oracle.next(), scan)
                }
                None => Transaction::begin(self.engine, None, Timestamp::ZERO),
            };
            // One budget per page, of the configured bytes: the label scratch
            // and the cursor the pass still holds, then the definitions the
            // page places under, what it reads, keeps, decodes and stages,
            // and the catalog facts it learns, each before the memory is
            // taken.
            let page_budget = page_budget(
                self.page_bytes,
                labels.held + start_after.as_ref().map_or(0, Vec::capacity),
            )?;
            txn.charge_writes_to(Some(std::sync::Arc::clone(&page_budget)));
            let view = txn.snapshot().ok_or_else(|| {
                StoreError::Invariant("a reconciliation page reads at no snapshot".into())
            })?;
            let placing = match self.page_definitions(&mut txn, view, &page_budget)? {
                PageDefinitions::Placing(placing) => placing,
                PageDefinitions::Lags => {
                    drop(txn);
                    self.await_view_past(view, scan, &mut lag_deadline)?;
                    continue;
                }
                PageDefinitions::Moved => continue,
            };
            if placing.is_empty() {
                // A change moving no label's carriers (an implication
                // already reached through another) was published with no
                // parts: nothing is to be placed. Parts gone after a page
                // committed were concluded or withdrawn meanwhile.
                if !proposed_any {
                    return Ok(0);
                }
                return Err(BackfillError::Superseded);
            }
            proposed_any = true;
            let page = match self.stage_page(
                &mut txn,
                (&placing, view),
                (&prefix, start_after.as_deref(), pace.size),
                &mut labels,
                &page_budget,
            ) {
                Ok(page) => page,
                Err(error) => {
                    retry_smaller(&mut pace, error)?;
                    continue;
                }
            };
            let landing = if LocalNodeStore.condition_unchanged(&mut txn, &page.read)? {
                landing(commit(&mut txn))?
            } else {
                Landing::LostToAWrite
            };
            match landing {
                Landing::Landed => {}
                Landing::RefusedByLog => {
                    pace.conflicted()?;
                    continue;
                }
                Landing::LostToAWrite => {
                    // Read again below the commit in flight that refused it,
                    // the page would be refused again at once.
                    drop(txn);
                    if !self.await_view_past(view, scan, &mut lag_deadline)? {
                        pace.conflicted()?;
                    }
                    continue;
                }
            }
            pace.committed();
            lag_deadline = None;
            placed += page.placed;
            if page.exhausted {
                return Ok(placed);
            }
            start_after = page.last_key;
        }
    }

    /// The indexes with proposed parts of the certification, each bound in
    /// `txn` to its record as read: one the conclusion moved refuses the
    /// page.
    ///
    /// Each definition must be one the snapshot `view` holds, the catalog
    /// the page judges nodes by being read there: the page binds to the
    /// version of that read. One it holds otherwise either moved since the
    /// listing, or was written by a commit the snapshot stands below.
    fn page_definitions(
        &self,
        txn: &mut Transaction<'_>,
        view: u64,
        budget: &QueryBudget,
    ) -> Result<PageDefinitions, BackfillError> {
        let store = LocalIndexStore::new(self.engine);
        let proposed =
            |p: &SelectionPart| p.operation == self.operation && p.state == PartState::Proposed;
        let defs = store.definitions_with_part(proposed, budget)?;
        charge(budget, defs.len() * core::mem::size_of::<Placing>())?;
        let mut placing: Vec<Placing> = Vec::with_capacity(defs.len());
        for def in defs {
            let Some(label) = def.selection.iter().find(|p| proposed(p)).map(|p| p.label) else {
                continue;
            };
            let held = store
                .definition_versioned_at(view, def.id)?
                .filter(|(stored, _)| *stored == def);
            let Some((_, version)) = held else {
                return Ok(if store.definition_version_as(&def)?.is_some() {
                    PageDefinitions::Lags
                } else {
                    PageDefinitions::Moved
                });
            };
            txn.bind_index_condition(&def.schema_key(), Some(version))
                .map_err(StoreError::from)?;
            placing.push(Placing { def, label });
        }
        Ok(PageDefinitions::Placing(placing))
    }

    /// Read one page of at most `size` rows under `prefix` after
    /// `start_after` and stage the placement of every node whose labels the
    /// two interpretations disagree on, both read at the page's own snapshot
    /// `view`.
    fn stage_page(
        &self,
        txn: &mut Transaction<'_>,
        (placing, view): (&[Placing], u64),
        (prefix, start_after, size): (&[u8], Option<&[u8]>, usize),
        labels: &mut CarriedLabels,
        budget: &QueryBudget,
    ) -> Result<StagedPage, BackfillError> {
        let mut in_force = CatalogMembership::at(self.engine, view).charged_to(budget);
        let mut candidate = CatalogMembership::candidates_at(self.engine, view).charged_to(budget);
        let projection = Projection::of(placing, self.interner, budget)?;
        let mut held = budget.empty_charge();
        let page =
            LocalNodeStore.prefix_scan_paged_charged(txn, prefix, start_after, size, &mut held)?;
        charge(budget, page.rows.len() * core::mem::size_of::<Vec<u8>>())?;
        let mut read = Vec::with_capacity(page.rows.len());
        let mut placed = 0u64;
        for (key, bytes) in &page.rows {
            let Some(owner) = stored_owner(key) else {
                continue;
            };
            labels.read(owner, bytes, (&mut in_force, &mut candidate), budget)?;
            if labels.agree() {
                continue;
            }
            self.place_node(txn, placing, &projection, (owner, bytes), labels, budget)?;
            placed += 1;
            charge(budget, key.len())?;
            read.push(key.clone());
        }
        Ok(StagedPage {
            read,
            placed,
            exhausted: page.exhausted,
            last_key: page.last_key,
        })
    }

    /// Stage in `txn` the postings and entries of the node row `bytes` of
    /// `owner`, whose `labels` the two interpretations disagree on, in every
    /// index of `placing` they move.
    fn place_node(
        &self,
        txn: &mut Transaction<'_>,
        placing: &[Placing],
        projection: &Projection<'_>,
        (owner, bytes): (EntryOwner, &[u8]),
        labels: &CarriedLabels,
        budget: &QueryBudget,
    ) -> Result<(), BackfillError> {
        // Decoded for the first index that reads it.
        let mut row = None;
        for Placing { def, label } in placing {
            match def.index_type {
                // The lookup moves the postings of every label the two
                // interpretations disagree on.
                IndexType::Labels => LocalIndexStore::new(self.engine).stage_label_postings_txn(
                    txn,
                    def,
                    self.shard_id,
                    NodeId::from_raw(owner.node_id),
                    LabelMembership::settled(&labels.in_force),
                    LabelMembership {
                        in_force: &labels.in_force,
                        candidate: &labels.candidate,
                    },
                )?,
                // A B-tree index moves only its own label's entry.
                IndexType::BTree => {
                    let carried = labels.carried(*label);
                    if carried.in_force == carried.candidate {
                        continue;
                    }
                    let (record, _) = match &mut row {
                        Some(row) => row,
                        none => none.insert(projection.read(owner, bytes, budget)?),
                    };
                    place_entry(
                        self.engine,
                        txn,
                        self.shard_id,
                        def,
                        carried,
                        owner,
                        &record_lookup(record, self.interner),
                        &|name: &str| self.interner.lookup(name),
                    )?;
                }
                // Publication refuses a change moving the carriers of any
                // other kind of index.
                _ => {}
            }
        }
        Ok(())
    }
}

/// Wait until every commit of the engine's namespace at or below `at` that
/// could change what `scan` reads has landed: until `until` (`None`: however
/// long that takes), ending when the process closes. Returns whether there
/// was one to wait for.
fn await_landed(
    engine: &StorageEngine,
    at: u64,
    scan: NodeScan<'_>,
    until: Option<std::time::Instant>,
    stop: Option<&core::sync::atomic::AtomicBool>,
) -> Result<bool, BackfillError> {
    use coordinode_storage::engine::pending::AwaitEnd;
    match engine.pending_commits().await_scan_complete_at(
        at,
        engine.view_scope(),
        scan,
        until,
        stop.unwrap_or(&super::build::NEVER_STOPPED),
    ) {
        Ok(waited) => Ok(waited),
        Err(AwaitEnd::Stopped) => Err(BackfillError::Stopped),
        Err(AwaitEnd::TimedOut(_)) => Err(BackfillError::Contended),
    }
}

/// Folding of the parts a concluded change left: put in force, the gained
/// entries move into the index's own and the retired ones are removed;
/// withdrawn, the retired entries move back and the gained ones are
/// removed. Each part is dropped from its definition once empty, what the
/// change left pending for the label's counter settled in that same
/// commit, so readers go back to one scope and the counter.
pub(crate) struct Fold<'a> {
    /// The storage engine.
    pub engine: &'a StorageEngine,
    /// The timestamp oracle; `None` for a direct-mode engine.
    pub oracle: Option<&'a TimestampOracle>,
    /// Set when the process is closing.
    pub stop: Option<&'a core::sync::atomic::AtomicBool>,
    /// The writers' registry, told each definition a step changed as soon
    /// as it commits: a writer still bound to the definition before the
    /// step is refused at its commit.
    pub registry: Option<&'a super::IndexRegistry>,
    /// Told of each part dropped, once the writers know the definition
    /// without it: those waiting for that part need not wait for the rest.
    pub dropped: Option<&'a dyn Fn()>,
    /// Where the fold stands aside for the changes rewriting the same
    /// definitions: between two of its steps, never within one.
    pub turns: Option<&'a FoldTurns>,
    /// Entries one fold transaction moves and parts it drops, together (at
    /// least one).
    pub page: usize,
    /// Bytes one fold transaction may stage, scratch included.
    pub page_bytes: u64,
}

impl Fold<'_> {
    /// Fold every concluded part of every index, committing each step
    /// through `commit`. Returns the parts dropped.
    ///
    /// A step refused for a write its view does not hold is taken again once
    /// the commits in flight that hold the view below that write have
    /// landed, however long they take: until then it would be refused again.
    /// Such a refusal is no conflict lost to a writer, and does not count as
    /// one.
    ///
    /// # Errors
    ///
    /// [`BackfillError::Stopped`] once the process is closing; a storage or
    /// commit failure; [`BackfillError::Contended`] when writers kept moving
    /// what a step read.
    pub(crate) fn run(
        &self,
        commit: &mut dyn FnMut(&mut Transaction<'_>) -> Result<(), CommitError>,
    ) -> Result<u64, BackfillError> {
        let store = LocalIndexStore::new(self.engine);
        let row_trees = LocalNodeStore::row_trees(self.engine);
        // A step reads the index's entries and its definition, no node row: a
        // commit in flight whose one effect is a node row of this namespace
        // holds back neither its view nor its validation. Any other commit, an
        // index entry or one of unknown effects among them, does.
        let scan = NodeScan {
            trees: &row_trees,
            prefix: None,
        };
        let mut dropped = 0u64;
        // A step's page is the entries it moves and the parts it drops.
        let mut pace = PagePace::new(self.page);
        loop {
            check_stop(self.stop)?;
            let step = self.turns.map(|turns| turns.step(self.stop)).transpose()?;
            // One budget per step, before anything is read: the definitions
            // it reads, then what it stages and the scratch it grows.
            let step_budget = std::sync::Arc::new(QueryBudget::new(self.page_bytes));
            let Some(def) = concluded_definition(&store, &step_budget)? else {
                return Ok(dropped);
            };
            let Some(version) = store.definition_version_as(&def)? else {
                continue;
            };
            let mut txn = self.begin(scan);
            txn.bind_index_condition(&def.schema_key(), Some(version))
                .map_err(StoreError::from)?;
            // What the step stages is charged to the same bytes, each write
            // before it is buffered.
            txn.charge_writes_to(Some(step_budget));
            let (emptied, next_def) = match self.stage_step(&store, &mut txn, &def, pace.size) {
                Ok(staged) => staged,
                Err(error) => {
                    retry_smaller(&mut pace, error.into())?;
                    continue;
                }
            };
            // Until the registry holds the definition this commit writes,
            // whoever writes the index reads the stored one: a transaction
            // begun once the commit shows would otherwise be refused for a
            // change made before it.
            let committing = match (self.registry, &next_def) {
                (Some(registry), Some(folded)) => Some(registry.fold_committing(folded.id)),
                _ => None,
            };
            let view = txn.snapshot();
            let committed = commit(&mut txn);
            let refused_for_a_write = matches!(committed, Err(CommitError::Conflict(_)));
            if !landed(committed)? {
                // Neither the step's view nor its turn is held through the
                // wait.
                drop(txn);
                drop(committing);
                drop(step);
                // The definition's write may be above several commits in
                // flight, any other only shows that the view is held.
                let below = view.filter(|_| refused_for_a_write);
                self.await_refusing(below.map(|view| view.max(version)), scan, &mut pace)?;
                continue;
            }
            pace.committed();
            dropped += emptied;
            if let (Some(registry), Some(folded)) = (self.registry, next_def) {
                registry
                    .register_published(self.engine, folded.id)
                    .map_err(StoreError::from)?;
            }
            drop(committing);
            drop(step);
            if emptied != 0
                && let Some(dropped) = self.dropped
            {
                dropped();
            }
            #[cfg(any(test, feature = "test-hooks"))]
            if super::lifecycle::fold_stops_after(emptied != 0) {
                return Err(BackfillError::Stopped);
            }
        }
    }

    /// Stage in `txn` one step over the concluded parts of `def`: as many of
    /// them as a page of `page` holds, one after another, an entry moved and a
    /// part dropped taking one place each, a part emptied by the last place
    /// going with it. The definition is rewritten once
    /// for all the parts dropped, every rewrite refusing the writers still
    /// bound to the one before. Returns how many were, with the definition
    /// without them; none when the page ended within the first.
    fn stage_step(
        &self,
        store: &LocalIndexStore<'_>,
        txn: &mut Transaction<'_>,
        def: &IndexDefinition,
        page: usize,
    ) -> Result<(u64, Option<IndexDefinition>), StoreError> {
        let mut left = page;
        let mut emptied = 0u64;
        let mut folded = None;
        for part in def.selection.iter().filter(|p| is_concluded(p)) {
            if holds_members(*part) {
                match store.move_scope_page_txn(txn, part.part, def.generation, left)? {
                    Some(moved) => left -= moved,
                    None => break,
                }
            } else {
                store.clear_txn(txn, part.part)?;
            }
            let folded = folded.get_or_insert_with(|| def.clone());
            folded.drop_part(part.part);
            if def.index_type == IndexType::Labels && !folded.has_parts_for(part.label) {
                settle_count(self.engine, txn, *part)?;
            }
            emptied += 1;
            // The place of the part itself, and one for the next to begin in.
            if left <= 1 {
                break;
            }
            left -= 1;
        }
        if let Some(folded) = &folded {
            store.put_definition_txn(txn, folded)?;
        }
        Ok((emptied, folded))
    }

    /// Wait for the commits in flight below `below` that refused a step
    /// reading `scan`. With none, another writer won or the log refused the
    /// step for a reason of its own, which `pace` counts.
    fn await_refusing(
        &self,
        below: Option<u64>,
        scan: NodeScan<'_>,
        pace: &mut PagePace,
    ) -> Result<(), BackfillError> {
        let waited = match below {
            Some(below) => await_landed(self.engine, below, scan, None, self.stop)?,
            None => false,
        };
        if waited { Ok(()) } else { pace.conflicted() }
    }

    /// The transaction of one step, reading `scan`.
    fn begin(&self, scan: NodeScan<'_>) -> Transaction<'_> {
        let Some(oracle) = self.oracle else {
            return Transaction::new(self.engine, None, Timestamp::ZERO, None);
        };
        Transaction::begin_for_scan(self.engine, Some(oracle), oracle.next(), scan)
    }
}

/// Whether the change `part` belongs to is concluded, so that the part is the
/// fold's to drop.
fn is_concluded(part: &SelectionPart) -> bool {
    part.state != PartState::Proposed
}

/// An index with a part of a concluded change to its label; `None` when there
/// is none. The definition comes without its vector and text configurations
/// and is written back by the step: only a label lookup or a B-tree index,
/// which have none, keeps parts.
fn concluded_definition(
    store: &LocalIndexStore<'_>,
    budget: &QueryBudget,
) -> Result<Option<IndexDefinition>, BackfillError> {
    let next = store
        .definitions_with_part(is_concluded, budget)?
        .into_iter()
        .next();
    if let Some(def) = &next
        && !matches!(def.index_type, IndexType::Labels | IndexType::BTree)
    {
        return Err(StoreError::Invariant(format!(
            "index {} of kind {:?} keeps parts of a label's implication change",
            def.id, def.index_type
        ))
        .into());
    }
    Ok(next)
}

/// Whether the entries of the concluded `part` are members of the index:
/// gained in force and retired withdrawn, moved into the index's own
/// entries. The others are read by nobody now.
fn holds_members(part: SelectionPart) -> bool {
    matches!(
        (part.state, part.role),
        (PartState::InForce, PartRole::Gained) | (PartState::Withdrawn, PartRole::Retired)
    )
}

/// Settle what the change `part` belongs to left pending for the count of
/// its label, in the commit dropping the label's last part: added to the
/// counter when it was put in force, dropped when withdrawn. No step reads
/// the label's postings, so the cost does not grow with the label.
fn settle_count(
    engine: &StorageEngine,
    txn: &mut Transaction<'_>,
    part: SelectionPart,
) -> Result<(), StoreError> {
    use coordinode_modality::{
        LocalSchemaStore, LocalStatsStore, SchemaStore as _, StatsStore as _,
    };
    let Some(name) = LocalSchemaStore::new(engine).label_name(part.label)? else {
        return Ok(());
    };
    LocalStatsStore.settle_pending(
        txn,
        (part.operation.as_raw(), part.label, &name),
        part.state == PartState::InForce,
    )
}

/// The owner of the entries of the stored node row under `key`: the node,
/// or for a temporal node the version the key names. `None` for a key that
/// is not a node row.
fn stored_owner(key: &[u8]) -> Option<EntryOwner> {
    match decode_node_key(key) {
        Some((_, node_id)) => Some(EntryOwner::node(node_id.as_raw())),
        None => decode_temporal_node_key(key)
            .map(|(_, node_id, valid_from)| EntryOwner::version(node_id.as_raw(), valid_from)),
    }
}

#[cfg(test)]
std::thread_local! {
    /// What a test runs once [`propose_parts_txn`] has listed the indexes on
    /// the affected labels and before it reads each, taken by the next one.
    static AFTER_PARTS_LISTED: core::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { core::cell::RefCell::new(None) };
}

#[cfg(test)]
fn after_parts_listed() {
    if let Some(hook) = AFTER_PARTS_LISTED.take() {
        hook();
    }
}

/// Stage, in the commit publishing the candidates of certification
/// `operation`, a gained and a retired part for each label of `affected`
/// (with its name) in the label lookup and in every B-tree index on it,
/// each conditioned on its record as read: from that commit every writer
/// keeps both interpretations, and one still holding an index as it was is
/// refused at its commit. `scope` is what
/// [`super::overlap::admit_changes_txn`] found the change to depend on.
///
/// # Errors
///
/// [`StoreError::PartsNotFolded`] for a label whose earlier change is
/// concluded and its parts not folded yet, or for a label moved by such a
/// change `scope` overlaps, which
/// [`super::IndexBuildService::outwait_fold`] waits for;
/// [`StoreError::Invariant`] for a label another change is certified for,
/// or for an index on an affected label of a kind that does not take moved
/// carriers; a storage failure.
pub fn propose_parts_txn(
    engine: &StorageEngine,
    txn: &mut Transaction<'_>,
    operation: GenerationId,
    affected: &[(LabelId, String)],
    scope: &super::overlap::ChangeScope,
) -> Result<(), StoreError> {
    // Nothing moves, so nothing kept for views before an earlier change is
    // in the way.
    if affected.is_empty() {
        return Ok(());
    }
    let indexes = LocalIndexStore::new(engine);
    // Only the definitions on an affected label, the lookup, and those still
    // keeping parts of a concluded change are read whole; the rest of the
    // catalog is passed over by its head, charged to the statement's budget
    // while each is looked at.
    let budget = coordinode_modality::index::WriteBudget::of(txn);
    let on_affected = indexes.definitions_where(
        |head| {
            head.index_type == IndexType::Labels
                || affected.iter().any(|(_, name)| name == head.label)
                || head.parts.iter().any(|p| p.state != PartState::Proposed)
        },
        budget.get(),
    )?;
    #[cfg(test)]
    after_parts_listed();
    // A change concluded since the view is caught by the definitions read
    // for `scope`; one concluded before it left its parts in this listing,
    // unless they are folded. Each change is judged once per label.
    let mut judged: Vec<(GenerationId, LabelId)> = Vec::new();
    let mut held = budget.get().empty_charge();
    for part in on_affected.iter().flat_map(|def| &def.selection) {
        let change = (part.operation, part.label);
        if part.state != PartState::Proposed && !judged.contains(&change) {
            budget.get().work(1 + judged.len() as u64)?;
            // Four times its size for a list that doubles.
            held.grow(4 * size_of::<(GenerationId, LabelId)>() as u64)?;
            judged.push(change);
            scope.admit_beside(engine, txn, part)?;
        }
    }
    let mut parts = budget.get().empty_charge();
    for def in on_affected {
        let labels = match def.index_type {
            IndexType::Labels => affected,
            // Each label is affected once.
            _ => affected
                .iter()
                .find(|(_, name)| *name == def.label)
                .map_or(&[][..], std::slice::from_ref),
        };
        let Some((_, name)) = labels.first() else {
            continue;
        };
        match def.index_type {
            IndexType::Labels | IndexType::BTree => {}
            // A text or vector index keeps the members of both
            // interpretations apart itself and learns where the change
            // stands from the catalog: it keeps no parts of its own.
            IndexType::Text | IndexType::Hnsw => continue,
            other => {
                return Err(StoreError::Invariant(format!(
                    "the change moves the carriers of :{name}, which the {other:?} index {} \
                     covers; an index of that kind does not take moved carriers",
                    def.name.as_deref().unwrap_or("(unnamed)")
                )));
            }
        }
        // The definition the parts are proposed on is the one read here with
        // its version: a build or a fold may have moved it since the listing,
        // which only named it. One dropped since keeps no parts.
        // The definition before went with its parts.
        parts.shrink(parts.bytes());
        let Some((mut def, version)) =
            indexes.definition_for_placement_versioned(def.id, &mut parts)?
        else {
            continue;
        };
        // The commit rewrites the definition as read here while that version
        // stands, even when it was written after the snapshot, as the lookup
        // the same publication provisioned before it drew from the allocator
        // is, or an index a fold has just finished with. The lookup is every
        // label's: its build may publish it ready, or a fold take back the
        // parts of another label, before the commit, which the rewrite stands
        // on. Any other change after this read refuses the commit.
        if def.index_type == IndexType::Labels {
            indexes.build_on_definition_past_upkeep_txn(txn, &def, version)?;
        } else {
            indexes.build_on_definition_txn(txn, def.id, version)?;
        }
        coordinode_core::budget::reserve_charged(&mut def.selection, 2 * labels.len(), &mut parts)?;
        for &(label, ref name) in labels {
            budget.get().work(1 + def.selection.len() as u64)?;
            // An earlier change keeps parts until its fold brings them back
            // to the index's own entries, whether it is still certified or
            // already concluded. Only the second is a matter of waiting for
            // the fold; how long a proof takes nobody can say.
            let mut kept = def.selection.iter().filter(|p| p.label == label).peekable();
            if kept.peek().is_some() {
                return Err(if kept.any(|p| p.state == PartState::Proposed) {
                    StoreError::Invariant(format!(
                        "an earlier change moving the carriers of :{name} is still being \
                         certified; wait for it or cancel it"
                    ))
                } else {
                    StoreError::PartsNotFolded {
                        label,
                        name: name.clone(),
                    }
                });
            }
            let gained = indexes.allocate_generation_txn(txn)?;
            let retired = indexes.allocate_generation_txn(txn)?;
            def.propose_parts(label, operation, gained, retired);
        }
        indexes.put_definition_txn(txn, &def)?;
    }
    Ok(())
}

/// Register every index with parts of the certification `operation` with
/// this member's writers as its record now stands: after a commit that
/// proposed or concluded them. Only those definitions are read whole, each
/// charged to `budget`; the rest of the catalog is passed over by its parts.
///
/// # Errors
///
/// A catalog read failure, or the budget's refusal.
pub fn register_parts_of(
    engine: &StorageEngine,
    registry: &super::IndexRegistry,
    operation: GenerationId,
    budget: &coordinode_core::budget::QueryBudget,
) -> Result<(), StoreError> {
    // Only a lookup or a B-tree index keeps parts, and either is whole as
    // read for placement.
    for def in
        LocalIndexStore::new(engine).definitions_with_part(|p| p.operation == operation, budget)?
    {
        registry
            .register_published(engine, def.id)
            .map_err(StoreError::from)?;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
