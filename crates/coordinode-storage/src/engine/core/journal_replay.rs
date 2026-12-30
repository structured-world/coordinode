//! Replaying the store's own journal at the open.
//!
//! An oracle-backed standalone engine journals every proposal to a retained
//! oplog. Each tree records, in-band, which journal indices it physically
//! holds (`engine::coverage`); at the open, entry `i` is replayed into tree
//! `t` iff `t`'s record lacks `i`, at seqno `entry.ts`, with its marker. A
//! commit's timestamp is its MVCC version, not its position on disk: a
//! late-finalized commit can sit in a memtable behind a flushed newer one,
//! so no seqno comparison can stand in for the record.
//!
//! Columnar tables live outside the partition trees. What they hold of the
//! journal is read with the trees' records, before anything changes; their
//! rows are collected by the replay and written in a second pass, once every
//! namespace's set is open.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

#[cfg(feature = "columnar")]
use lsm_tree::AbstractTree as _;
use lsm_tree::AnyTree;

use super::deployment_bootstrap::{RebuildInputs, Settled};
use super::namespace_open::{self, TreeOpener};
use super::{
    OpenRepair, RebuildTarget, group_history_evidence, read_rebuild_intents, write_rebuild_intent,
};
use crate::engine::config::StorageConfig;
#[cfg(feature = "columnar")]
use crate::engine::coverage::Coverage;
use crate::engine::coverage::{Domain, TreeCoverage};
use crate::engine::footprint::Footprints;
use crate::engine::open_sets::SetTrees;
use crate::engine::oplog_journal::{
    EmbeddedOplog, OplogJournalConfig, apply_oplog_ops_at, op_partition,
};
use crate::engine::partition::Partition;
use crate::engine::pending::PendingCommits;
use crate::engine::scope::{NamespaceId, Scope, TreeId};
use crate::error::{StorageError, StorageResult};
use crate::oplog::entry::{OplogEntry, OplogOp};
use crate::oplog::manager::FoundLog;

/// What the replay leaves for the second pass, which writes the rows of
/// `STORAGE COLUMNAR` tables.
#[cfg(feature = "columnar")]
#[derive(Default)]
pub(super) struct ColumnarReplay {
    rows: Vec<ColumnarRow>,
    /// What each table says it holds of the journal.
    covered: HashMap<(NamespaceId, String), TreeCoverage>,
}

#[cfg(feature = "columnar")]
impl ColumnarReplay {
    /// Read what each table of `set` says it holds of the journal.
    fn read_tables(&mut self, set: &SetTrees) -> StorageResult<()> {
        let (Scope::Namespace(namespace), Some(registry)) = (set.scope(), set.columnar()) else {
            return Ok(());
        };
        for table_id in registry.table_ids() {
            if let Some(tree) = registry.get(&table_id) {
                let held = TreeCoverage::read(&tree, Domain::Journal)?;
                self.covered.insert((namespace, table_id), held);
            }
        }
        Ok(())
    }
}

/// One journalled `STORAGE COLUMNAR` row, kept for the second pass.
#[cfg(feature = "columnar")]
struct ColumnarRow {
    namespace: NamespaceId,
    table_id: String,
    key: Vec<u8>,
    value: Vec<u8>,
    ts: u64,
    index: u64,
}

/// What reading the journal left for the rest of the open.
#[derive(Default)]
pub(super) struct Replayed {
    /// The journal, open for writes; `None` for a store that keeps none.
    pub(super) journal: Option<EmbeddedOplog>,
    /// Whether the rebuild the deployment's records were owed ran.
    pub(super) deployment_rebuilt: bool,
    #[cfg(feature = "columnar")]
    pub(super) columnar: ColumnarReplay,
}

/// The open's trees, as the journal is replayed into them.
pub(super) struct JournalReplay<'a> {
    config: &'a StorageConfig,
    footprints: &'a Footprints,
    /// The deployment's trees.
    trees: &'a HashMap<Partition, AnyTree>,
    /// The deployment's records tree, one of `trees`.
    records: &'a AnyTree,
    opener: &'a TreeOpener,
    /// Every namespace open so far; a replayed creation adds its own.
    namespace_sets: &'a mut BTreeMap<NamespaceId, SetTrees>,
    open_repairs: &'a mut Vec<OpenRepair>,
    /// What each tree says it holds of the journal.
    covered: HashMap<TreeId, TreeCoverage>,
    /// Trees whose rebuild was owed before the open read their coverage.
    owed: Vec<TreeId>,
    /// Trees left to the rebuild that follows the open.
    rebuilding: Vec<TreeId>,
    #[cfg(feature = "columnar")]
    columnar: ColumnarReplay,
}

impl<'a> JournalReplay<'a> {
    pub(super) fn new(
        config: &'a StorageConfig,
        footprints: &'a Footprints,
        trees: &'a HashMap<Partition, AnyTree>,
        opener: &'a TreeOpener,
        namespace_sets: &'a mut BTreeMap<NamespaceId, SetTrees>,
        open_repairs: &'a mut Vec<OpenRepair>,
    ) -> StorageResult<Self> {
        Ok(Self {
            config,
            footprints,
            trees,
            records: crate::engine::local_journal::tree_of(trees, Partition::Deployment)?,
            opener,
            namespace_sets,
            open_repairs,
            covered: HashMap::new(),
            owed: Vec::new(),
            rebuilding: Vec::new(),
            #[cfg(feature = "columnar")]
            columnar: ColumnarReplay::default(),
        })
    }

    /// Open the journal and replay it into every tree that lacks an entry
    /// of it, running the rebuild `settled` says the deployment's records are
    /// owed before the replay; `repair` is the repair it answers. A refusal
    /// comes before the first change to the store.
    ///
    /// # Errors
    ///
    /// [`StorageError::GroupMemberStore`] for a store whose history is a
    /// group's log; [`StorageError::CoverageUnprovable`] when a tree lacks an
    /// entry the journal no longer holds; a rebuild refused; a read or write
    /// failure.
    pub(super) fn run(
        mut self,
        mut journal_config: OplogJournalConfig,
        pending_commits: &Arc<PendingCommits>,
        settled: Settled,
        repair: Option<&OpenRepair>,
    ) -> StorageResult<Replayed> {
        // No oplog-eligible (Durable/Degraded) endpoint: an in-memory /
        // no-persistence config. Durability is best-effort; no journal.
        let Ok(endpoint) = self.config.select_oplog_endpoint(0) else {
            return Ok(Replayed::default());
        };
        journal_config.max_segment_bytes = crate::engine::footprint::journal_segment_bytes(
            endpoint.hard_limit_bytes,
            journal_config.max_segment_bytes,
        );
        // A store whose history is a group's log is refused before its log
        // is opened as a journal: an entry written here would never reach
        // the group.
        if let Some(evidence) = group_history_evidence(&endpoint.path, self.trees)? {
            return Err(StorageError::GroupMemberStore {
                path: self.config.data_dir().display().to_string(),
                evidence,
            });
        }
        let dir = endpoint.path.join("oplog").join("0");
        // Read and judged before anything of the store changes: a refused
        // one keeps its files as they are.
        let found = FoundLog::read(&dir, 0)?;
        let damaged = self.read_coverage(settled.owed.is_some())?;
        // One past the last entry applied, as the journal and every other
        // tree say. An index a tree records as covered, or that a segment
        // past a loss held, is never handed out again.
        let next = crate::engine::local_journal::refuse_uncovered(
            &found,
            &self.covered,
            self.tables_next(),
            |id, _| self.rebuilding.contains(&id),
        )?;
        let rebuild = settled
            .rebuild
            .map(|rebuild| {
                rebuild.prove(
                    self.config,
                    self.footprints,
                    self.opener.repair_policy,
                    found.entries(),
                    next,
                )
            })
            .transpose()?;
        // No missing history is refused from here on. The rebuilds owed are
        // on disk before the journal is repaired and before a tree is
        // cleared.
        if let Some(owed) = settled.owed {
            owed.write(self.config.data_dir(), self.footprints)?;
        }
        for id in damaged {
            write_rebuild_intent(self.config.data_dir(), RebuildTarget::Tree(id))?;
        }
        let (mut journal, entries) = EmbeddedOplog::open_found(
            found,
            &journal_config,
            Some(Arc::clone(pending_commits)),
            self.footprints.clone(),
        )?;
        journal.advance_next_index(next);
        // The deployment records' rebuild, before the replay: the rebuilt
        // tree holds every entry below `next`, and the replay leaves the tree
        // to it.
        let deployment_rebuilt = rebuild.is_some();
        if let Some(rebuild) = rebuild {
            rebuild.run(RebuildInputs {
                config: self.config,
                records: self.records,
                repair,
                seqno: &self.opener.seqno,
                footprints: self.footprints,
                entries: &entries,
            })?;
        }
        self.replay(&entries)?;
        Ok(Replayed {
            journal: Some(journal),
            deployment_rebuilt,
            #[cfg(feature = "columnar")]
            columnar: self.columnar,
        })
    }

    /// One past the last entry some columnar table records, 0 when none does.
    /// A table's flush syncs the journal first, so an index past the
    /// journal's end is one it lost. A table tells only that: it takes the
    /// rows written to it and is not folded while it takes none, so an index
    /// it lacks says nothing.
    fn tables_next(&self) -> u64 {
        #[cfg(feature = "columnar")]
        {
            let tables = self.columnar.covered.values();
            tables.map(TreeCoverage::next_uncovered).max().unwrap_or(0)
        }
        #[cfg(not(feature = "columnar"))]
        {
            0
        }
    }

    /// Read what each open tree says it holds of the journal.
    ///
    /// A tree without a coverage record is replayed every entry that touches
    /// it. No entry's effect can be durable in it: an entry's effects land in
    /// a tree in one batch with its marker, so whatever made them durable
    /// made the marker (or the base that folded it) durable too, and tables
    /// written outside the journal carry no entry. The replay is exact as
    /// long as the journal still holds every entry from the first. A purge is
    /// preceded by a fold into every tree, so a tree with no record behind a
    /// purged journal lost it (a lost tree, a lost manifest), and part of its
    /// history. The same holds for any index the journal no longer has: a
    /// purged prefix or a segment lost from the middle. Every tree must cover
    /// each such index itself, or the replay would skip an entry it never
    /// received.
    ///
    /// A tree whose rebuild was cut short is left alone: its record no longer
    /// says what it holds, and the repair that follows rebuilds it from the
    /// checkpoint and this journal. So is one whose record is damaged: those
    /// are returned, for the caller to owe them their rebuild once the store
    /// is not refused. `records_owed` says the deployment's records are owed
    /// one whose intent is not on disk yet.
    fn read_coverage(&mut self, records_owed: bool) -> StorageResult<Vec<TreeId>> {
        let data_dir = self.config.data_dir();
        // A rebuild owed already keeps its intent as it is: the Schema
        // tree's holds the records the rebuild puts back.
        self.owed = read_rebuild_intents(data_dir)?.trees;
        if records_owed {
            self.owed.push(TreeId::system(Partition::Deployment));
        }
        let system = self
            .trees
            .iter()
            .map(|(&part, tree)| (TreeId::system(part), tree));
        let namespaces = self.namespace_sets.values().flat_map(SetTrees::iter);
        let mut damaged = Vec::new();
        for (id, tree) in system.chain(namespaces) {
            let readable = note_coverage(id, tree, &mut self.covered)?;
            if !readable && !self.owed.contains(&id) {
                damaged.push(id);
            }
        }
        self.rebuilding = self.owed.iter().chain(&damaged).copied().collect();
        #[cfg(feature = "columnar")]
        for set in self.namespace_sets.values() {
            self.columnar.read_tables(set)?;
        }
        Ok(damaged)
    }

    /// Apply each of `entries` to the trees that lack it, in journal order.
    /// Nothing is flushed here: the journal keeps every replayed entry, and
    /// the markers the replay wrote are what a later crash replays them
    /// again against, each once.
    fn replay(&mut self, entries: &[OplogEntry]) -> StorageResult<()> {
        let mut replayed = 0usize;
        for entry in entries {
            // DERIVED work is derived first, from the whole entry: the data
            // partition it reads may already hold the entry.
            let ops = crate::oplog::convert::resolve_entry_ops(&entry.ops)?;
            // Each tree receives its ops as one batch at the entry's ts, with
            // the entry's marker last.
            for (id, ops) in &self.group_by_tree(entry, &ops)? {
                if !self.holds(id, entry.index) {
                    self.apply(id, ops, entry)?;
                    replayed += ops.len();
                }
            }
        }
        if replayed > 0 {
            tracing::info!(
                replayed,
                "oplog: replayed un-flushed entries from journal on open"
            );
        }
        Ok(())
    }

    /// Whether tree `id` takes nothing of entry `index`: it holds the entry,
    /// or its rebuild brings it.
    fn holds(&self, id: &TreeId, index: u64) -> bool {
        self.rebuilding.contains(id) || self.covered.get(id).is_some_and(|c| c.contains(index, 0))
    }

    /// The data ops of `entry`, resolved as `ops`, by the tree each writes.
    /// Its columnar rows are kept aside.
    fn group_by_tree<'o>(
        &mut self,
        entry: &OplogEntry,
        ops: &'o [OplogOp],
    ) -> StorageResult<HashMap<TreeId, Vec<&'o OplogOp>>> {
        let mut per_tree: HashMap<TreeId, Vec<&OplogOp>> = HashMap::new();
        // The namespace the rows after the last marker belong to;
        // `Some(None)` for one no longer live, whose rows are left out as
        // its apply leaves them out.
        let mut namespace: Option<Option<NamespaceId>> = None;
        for op in ops {
            if let OplogOp::Namespace { id } = op {
                namespace = Some(self.enter_namespace(NamespaceId::from_raw(*id))?);
                continue;
            }
            #[cfg(feature = "columnar")]
            if let OplogOp::ColumnarInsert {
                table_id,
                key,
                value,
            } = op
            {
                // A row of a namespace dropped since is not kept, as its
                // apply would not keep it.
                if let Some(Some(namespace)) = namespace {
                    self.columnar.rows.push(ColumnarRow {
                        namespace,
                        table_id: table_id.clone(),
                        key: key.clone(),
                        value: value.clone(),
                        ts: entry.ts,
                        index: entry.index,
                    });
                }
                continue;
            }
            let Some(part) = op_partition(op) else {
                continue;
            };
            let id = if part.is_deployment() {
                TreeId::system(part)
            } else {
                match namespace {
                    Some(Some(ns)) => TreeId::namespace(ns, part),
                    // A namespace dropped since: nothing of it is kept.
                    Some(None) => continue,
                    None => {
                        return Err(StorageError::Io(format!(
                            "journal entry {} writes the {} partition without naming its \
                             namespace",
                            entry.index,
                            part.name()
                        )));
                    }
                }
            };
            per_tree.entry(id).or_default().push(op);
        }
        Ok(per_tree)
    }

    /// `id` when its trees are open for the rows that follow, `None` when the
    /// namespace is no longer live. One an earlier entry created opens now:
    /// its record is replayed by then.
    fn enter_namespace(&mut self, id: NamespaceId) -> StorageResult<Option<NamespaceId>> {
        if self.namespace_sets.contains_key(&id) {
            return Ok(Some(id));
        }
        if !namespace_open::live_at(self.records, id, lsm_tree::SeqNo::MAX)? {
            return Ok(None);
        }
        let (set, repairs) = self.opener.open_namespace(id, self.records)?;
        self.open_repairs.extend(repairs);
        for (tree_id, tree) in set.iter() {
            let readable = note_coverage(tree_id, tree, &mut self.covered)?;
            if !readable && !self.owed.contains(&tree_id) {
                write_rebuild_intent(self.config.data_dir(), RebuildTarget::Tree(tree_id))?;
            }
        }
        #[cfg(feature = "columnar")]
        self.columnar.read_tables(&set)?;
        self.namespace_sets.insert(id, set);
        Ok(Some(id))
    }

    /// Write `ops` of `entry` to tree `id`, with the entry's marker.
    fn apply(&self, id: &TreeId, ops: &[&OplogOp], entry: &OplogEntry) -> StorageResult<()> {
        let (tree, installations) = match id.scope {
            Scope::System => (self.trees.get(&id.part), None),
            Scope::Namespace(ns) => {
                let set = self.namespace_sets.get(&ns);
                (
                    set.and_then(|set| set.get(id.part)),
                    set.and_then(|set| set.installations_of(id.part)),
                )
            }
        };
        let tree = tree.ok_or_else(|| StorageError::PartitionNotFound { name: id.name() })?;
        apply_oplog_ops_at(
            id.part,
            tree,
            installations,
            ops,
            entry.ts,
            entry.index,
            Domain::Journal,
        )
    }
}

/// Record in `covered` what tree `id` says it holds of the journal, and
/// return whether its record is readable. A tree whose record is damaged no
/// longer says what it holds: like a rebuild cut short, it is left out (and
/// so out of the replay), and the caller owes it a rebuild from the latest
/// checkpoint.
///
/// # Errors
///
/// The record cannot be read for another reason.
fn note_coverage(
    id: TreeId,
    tree: &AnyTree,
    covered: &mut HashMap<TreeId, TreeCoverage>,
) -> StorageResult<bool> {
    match TreeCoverage::read(tree, Domain::Journal) {
        Ok(record) => {
            covered.insert(id, record);
            Ok(true)
        }
        Err(e) if e.is_data_damage() => {
            tracing::warn!(
                tree = %id,
                error = %e,
                "a tree's journal coverage record is damaged; the tree is rebuilt from the \
                 latest checkpoint"
            );
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

/// Every namespace's columnar tables.
#[cfg(feature = "columnar")]
type Registries = HashMap<NamespaceId, Arc<crate::columnar::ColumnarTableRegistry>>;

/// Raise the shared seqno past any persisted columnar write (what the
/// partition trees hold does not say a columnar-only seqno line), then write
/// the journalled rows of `columnar` that did not reach an SST: the mirror of
/// the replay into the partition trees, routed to the table registries.
/// `coverage` is the store's, when it keeps a journal: the markers the tables
/// already hold are noted in it, for its next fold. A flush a hard limit of
/// `footprints` has no room for is left to the flush monitor.
#[cfg(feature = "columnar")]
pub(super) fn replay_columnar_rows(
    sets: &crate::engine::open_sets::OpenSets,
    footprints: &crate::engine::footprint::Footprints,
    seqno: &lsm_tree::SharedSequenceNumberGenerator,
    coverage: Option<&Coverage>,
    columnar: ColumnarReplay,
) -> StorageResult<()> {
    let registries: Registries = sets
        .namespace_sets()
        .iter()
        .filter_map(|set| match (set.scope(), set.columnar()) {
            (Scope::Namespace(ns), Some(registry)) => Some((ns, Arc::clone(registry))),
            _ => None,
        })
        .collect();
    for registry in registries.values() {
        if let Some(max) = registry.max_highest_seqno() {
            seqno.fetch_max(max + 1);
        }
    }
    // Without a journal there are no rows either.
    let Some(coverage) = coverage else {
        return Ok(());
    };
    // Each table's own coverage record decides, like a partition's. A table
    // that is gone was dropped: its rows are not brought back, and a table
    // created later under the same name starts its record past every entry
    // journalled before it (`open_columnar_table`).
    let ColumnarReplay { rows, covered } = columnar;
    for ((namespace, table_id), held) in &covered {
        // A namespace found dropped since took its tables with it.
        if registries.contains_key(namespace) {
            for index in held.marked_indices() {
                coverage.note_table_marker(*namespace, table_id, index);
            }
        }
    }
    let mut touched: std::collections::HashSet<(NamespaceId, String)> =
        std::collections::HashSet::new();
    let mut replayed = 0usize;
    for ColumnarRow {
        namespace,
        table_id,
        key,
        value,
        ts,
        index,
    } in rows
    {
        let Some(registry) = registries.get(&namespace) else {
            continue;
        };
        let table = (namespace, table_id);
        let (Some(tree), Some(held)) = (registry.get(&table.1), covered.get(&table)) else {
            continue;
        };
        if !held.contains(index, 0) {
            super::apply_columnar_row(&tree, key, value, ts, Some(index))?;
            coverage.note_table_marker(namespace, &table.1, index);
            touched.insert(table);
            replayed += 1;
        }
    }
    for (namespace, table_id) in &touched {
        if let Some(tree) = registries
            .get(namespace)
            .and_then(|registry| registry.get(table_id))
        {
            let attempt = footprints.flush_attempt();
            match tree.flush_active_memtable(0).map_err(StorageError::from) {
                Ok(()) => {
                    drop(attempt);
                    tree.persist_flushes()?;
                }
                // The table was refused before it was installed (an install
                // of unknown outcome is another error). The rows are replayed
                // and their journal stays: the flush runs again once room
                // comes back, and an open before that replays them again.
                Err(e) if e.is_out_of_room() => {
                    tracing::warn!(
                        namespace = %namespace,
                        table = %table_id,
                        error = %e,
                        "replayed columnar rows stay in memory: no room for their table yet"
                    );
                    attempt.failed();
                }
                Err(e) => return Err(e),
            }
        }
    }
    if replayed > 0 {
        tracing::info!(
            replayed,
            "oplog: replayed un-flushed columnar rows from journal on open"
        );
    }
    Ok(())
}
