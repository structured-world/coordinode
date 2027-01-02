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

use lsm_tree::{AbstractTree as _, AnyTree};

use coordinode_core::namespace::NamespaceState;
#[cfg(feature = "columnar")]
use coordinode_core::schema::label_id::LabelId;

use super::deployment_bootstrap::{
    ProvedRebuild, RebuildInputs, Settled, StagedRebuild, floor_of_own, tree_reads_whole,
};
use super::lost_records::open_copy_in_place;
use super::namespace_open::{self, TreeOpener};
use super::{
    OpenRepair, RebuildTarget, group_history_evidence, read_rebuild_intents, write_rebuild_intent,
};

#[cfg(feature = "columnar")]
use crate::engine::closed_sets::HeldSet;
use crate::engine::closed_sets::{Lifetimes, PurgeProof};
use crate::engine::config::StorageConfig;
#[cfg(feature = "columnar")]
use crate::engine::coverage::{Coverage, Mark};
use crate::engine::coverage::{Domain, TreeCoverage};
use crate::engine::footprint::Footprints;
use crate::engine::open_sets::SetTrees;
use crate::engine::oplog_journal::{
    EmbeddedOplog, OplogJournalConfig, apply_oplog_ops_at, op_partition,
};
use crate::engine::partition::Partition;
use crate::engine::pending::PendingCommits;
use crate::engine::rebuild::{
    checkpoint_root, journalled_whole, latest_checkpoint, uncovered_entry,
};
use crate::engine::scope::{NamespaceId, Scope, TreeId};
use crate::error::{StorageError, StorageResult};
use crate::oplog::entry::{OplogEntry, OplogOp};
use crate::oplog::manager::FoundLog;

/// What the replay leaves for the second pass, which writes the rows of
/// `STORAGE COLUMNAR` tables.
#[cfg(feature = "columnar")]
#[derive(Default)]
pub(super) struct ColumnarReplay {
    rows: Vec<ColumnarRows>,
    /// What each table says it holds of the journal.
    covered: HashMap<(NamespaceId, String), TreeCoverage>,
    /// The tables owed a rebuild, a crash having cut it short or the open
    /// having repaired them with loss: they need not hold what they did.
    rebuilding: Vec<(NamespaceId, String)>,
    /// The tables there at the last purge that found their namespace open, or
    /// at a close since, whose trees are gone: dropped since, or lost.
    gone: Vec<(NamespaceId, String)>,
    /// The tables in force, as far as the journal tells them.
    in_force: crate::engine::rebuild::TablesInForce,
    /// The names of the tables whose trees may be lost, of namespaces whose
    /// own catalog is owed a repair: once it is whole it tells which are.
    pub(super) suspects: Vec<(NamespaceId, String)>,
}

#[cfg(feature = "columnar")]
impl ColumnarReplay {
    /// Note the tables of `recorded`, by namespace, that `open` holds no tree
    /// of.
    fn note_gone(
        &mut self,
        recorded: &BTreeMap<NamespaceId, HeldSet>,
        open: &BTreeMap<NamespaceId, SetTrees>,
    ) {
        for (&namespace, held) in recorded {
            let Some(registry) = open.get(&namespace).and_then(SetTrees::columnar) else {
                continue;
            };
            let gone = held.table_ids().filter(|id| registry.get(id).is_none());
            self.gone.extend(gone.map(|id| (namespace, id.to_owned())));
        }
    }

    /// Read what each table of `set` says it holds of the journal. The record
    /// of one owed a rebuild tells nothing when it is damaged: like a table
    /// cut short of its rows, it is left to the rebuild.
    ///
    /// # Errors
    ///
    /// A table's record cannot be read, or is damaged with no rebuild owed.
    fn read_tables(&mut self, set: &SetTrees) -> StorageResult<()> {
        let (Scope::Namespace(namespace), Some(registry)) = (set.scope(), set.columnar()) else {
            return Ok(());
        };
        // A repair that lost nothing but a tail the journal gives back is
        // followed by no rebuild: the table must hold what it did.
        self.rebuilding.extend(
            set.table_repairs()
                .lock()
                .iter()
                .filter(|repair| repair.is_lossy())
                .map(|repair| (namespace, repair.table.clone())),
        );
        for table_id in registry.table_ids() {
            if let Some(tree) = registry.get(&table_id) {
                let table = (namespace, table_id);
                use crate::engine::coverage::none_if_owed;

                let owed = || Ok(self.rebuilding.contains(&table));
                let read = TreeCoverage::read(&tree, Domain::Journal);
                if let Some(held) = none_if_owed(read.map(Some), owed)? {
                    self.covered.insert(table, held);
                }
            }
        }
        Ok(())
    }

    /// Keep a row of table `table_id` of `namespace` in `entry`.
    fn keep_row(
        &mut self,
        (namespace, table_id): (NamespaceId, &str),
        entry: &OplogEntry,
        row: (Vec<u8>, Vec<u8>),
    ) {
        let of_entry = self.rows.iter_mut().rev();
        let kept = of_entry
            .take_while(|kept| kept.index == entry.index)
            .find(|kept| kept.namespace == namespace && kept.table_id == table_id);
        match kept {
            Some(kept) => kept.rows.push(row),
            None => self.rows.push(ColumnarRows {
                namespace,
                table_id: table_id.to_owned(),
                rows: vec![row],
                ts: entry.ts,
                index: entry.index,
            }),
        }
    }

    /// Refuse a table that lacks an entry below `purged`, where the journal
    /// `found` begins now, which `proof` says it held at the last purge that
    /// found its namespace open or at a close since: it is an earlier copy of
    /// itself, or of a dropped table of its name. A table made again under
    /// that name begins past every entry of the dropped one. A table that is
    /// gone is taken for a dropped one, as its drop leaves nothing in the
    /// journal.
    ///
    /// # Errors
    ///
    /// [`StorageError::CoverageUnprovable`].
    fn refuse_lost(
        &self,
        found: &FoundLog,
        purged: u64,
        proof: &PurgeProof,
        lifetimes: &Lifetimes,
    ) -> StorageResult<()> {
        let lost = self.covered.iter().find(|(id, held)| {
            let (namespace, table) = id;
            !lifetimes.dropped.contains(namespace)
                && !self.rebuilding.contains(id)
                && proof
                    .sets
                    .get(namespace)
                    .is_some_and(|closed| !closed.kept_by_table(table, held, purged))
        });
        match lost {
            None => Ok(()),
            Some(((namespace, table), _)) => Err(StorageError::CoverageUnprovable {
                path: found.dir().display().to_string(),
                tree: format!("{table} columnar table of {namespace}"),
                from: 0,
                to: purged,
            }),
        }
    }
}

/// The rows one journal entry holds of one `STORAGE COLUMNAR` table, kept for
/// the second pass, which writes them as one batch with the entry's marker.
#[cfg(feature = "columnar")]
struct ColumnarRows {
    namespace: NamespaceId,
    table_id: String,
    rows: Vec<(Vec<u8>, Vec<u8>)>,
    ts: u64,
    index: u64,
}

/// What a namespace's catalog says of the tree of one of its tables.
#[cfg(feature = "columnar")]
enum DeclaredTree {
    /// The table is declared with this label and lacks its tree, which no
    /// rebuild is owed for yet.
    Lost { label: LabelId, tree: String },
    /// The catalog is owed a repair itself: it tells once it is whole.
    CatalogOwed,
    /// The table is not declared, or its tree is there or owed already.
    NotLost,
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
    /// The first entry holding a row of a `STORAGE COLUMNAR` table, which
    /// this build applies to nothing.
    #[cfg(not(feature = "columnar"))]
    pub(super) unapplied_from: Option<u64>,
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
    /// Those of `rebuilding` whose intent is not on disk yet: written once
    /// the store is not refused.
    damaged: Vec<TreeId>,
    #[cfg(feature = "columnar")]
    columnar: ColumnarReplay,
    /// [`Replayed::unapplied_from`].
    #[cfg(not(feature = "columnar"))]
    unapplied_from: Option<u64>,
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
            damaged: Vec::new(),
            #[cfg(feature = "columnar")]
            columnar: ColumnarReplay::default(),
            #[cfg(not(feature = "columnar"))]
            unapplied_from: None,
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
        self.read_coverage(settled.owed.is_some())?;
        let rebuild = settled
            .rebuild
            .map(|rebuild| {
                rebuild.stage(
                    self.config,
                    self.footprints,
                    self.opener.repair_policy,
                    &self.opener.maintenance,
                    found.entries(),
                )
            })
            .transpose()?;
        // One past the last entry applied, as the journal and every other
        // tree say. An index a tree records as covered, or that a segment
        // past a loss held, is never handed out again.
        let next = self.prove_whole(&found, settled.whole, rebuild.as_ref())?;
        let rebuild = rebuild
            .map(|rebuild| rebuild.prove(found.entries(), next))
            .transpose()?;
        // The replay writes to memory alone, so what only the catalog at the
        // journal's end tells is judged, too, before the store changes. The
        // deployment's records say which namespaces are live: a rebuild they
        // are owed comes first, and with it the journal's repair.
        let replayed = rebuild.is_none();
        #[cfg(feature = "columnar")]
        let mut lost_tables = Vec::new();
        if replayed {
            self.replay(found.entries())?;
            #[cfg(feature = "columnar")]
            {
                lost_tables = self.lost_tables(&dir, found.entries(), next)?;
            }
        }
        // The rebuilds owed are on disk before the journal is repaired and
        // before a tree is cleared.
        if let Some(owed) = settled.owed
            && rebuild
                .as_ref()
                .is_none_or(ProvedRebuild::replaces_the_tree)
        {
            owed.write(self.config.data_dir(), self.footprints)?;
        }
        for id in self.damaged.drain(..) {
            write_rebuild_intent(self.config.data_dir(), RebuildTarget::Tree(id))?;
        }
        #[cfg(feature = "columnar")]
        self.owe_tables(&lost_tables)?;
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
                maintenance: &self.opener.maintenance,
            })?;
        }
        if !replayed {
            self.replay(&entries)?;
            #[cfg(feature = "columnar")]
            {
                let lost = self.lost_tables(&dir, &entries, next)?;
                self.owe_tables(&lost)?;
            }
        }
        Ok(Replayed {
            journal: Some(journal),
            deployment_rebuilt,
            #[cfg(feature = "columnar")]
            columnar: self.columnar,
            #[cfg(not(feature = "columnar"))]
            unapplied_from: self.unapplied_from,
        })
    }

    /// Refuse the store when a tree lacks an entry `found`, its journal, no
    /// longer holds; otherwise return one past the last entry applied. A tree
    /// covers the purged beginning by its own record. One of a namespace that
    /// was closed over a purge may instead still hold all it held when it
    /// closed, as the deployment's records say (`trusted`), or, where those
    /// are to be rebuilt, as the checkpoint of `rebuild` does. A namespace
    /// the journal itself shows created after the purged entries, or dropped,
    /// has nothing of them to account for. One the open repaired with loss is
    /// left to its rebuild where that is proved ([`Self::leave_to_rebuild`]).
    ///
    /// # Errors
    ///
    /// [`StorageError::CoverageUnprovable`], or the records or an entry
    /// cannot be read.
    fn prove_whole(
        &mut self,
        found: &FoundLog,
        trusted: bool,
        rebuild: Option<&StagedRebuild>,
    ) -> StorageResult<u64> {
        let own;
        let nothing = PurgeProof::default();
        let mut lifetimes = Lifetimes::default();
        let proof = if let Some(rebuild) = rebuild {
            for (id, record) in rebuild.catalog()? {
                if record.state == NamespaceState::Dropping {
                    lifetimes.dropped.insert(id);
                } else if !self.namespace_sets.contains_key(&id) {
                    // Nothing of it is on disk: it was never used, or it is
                    // lost whole.
                    for part in Scope::Namespace(id).partitions() {
                        self.covered
                            .insert(TreeId::namespace(id, part), TreeCoverage::default());
                    }
                }
            }
            rebuild.proof()
        } else if let Some(held) = self
            .covered
            .get(&TreeId::system(Partition::Deployment))
            .filter(|_| trusted)
        {
            own = PurgeProof::read(self.records, held)?;
            &own
        } else {
            &nothing
        };
        let next = match self.judge(found, proof, &lifetimes) {
            // Only now are the entries read for it: most opens need none.
            Err(StorageError::CoverageUnprovable { .. }) => {
                lifetimes.note(found.entries())?;
                match self.judge(found, proof, &lifetimes) {
                    Err(refusal @ StorageError::CoverageUnprovable { .. }) => self
                        .leave_to_rebuild(found, proof, &lifetimes)?
                        .ok_or(refusal)?,
                    judged => judged?,
                }
            }
            judged => judged?,
        };
        #[cfg(feature = "columnar")]
        self.columnar.note_gone(&proof.sets, self.namespace_sets);
        Ok(next)
    }

    /// Leave the trees this open repaired with loss, and which no longer say
    /// they hold what the journal purged, to the rebuild that follows it, and
    /// return what [`Self::judge`] then does. `None`, changing nothing, unless
    /// the latest checkpoint is this store's own, its copies of them read
    /// whole and with `found` hold every entry of each, and no other tree
    /// lacks one.
    ///
    /// # Errors
    ///
    /// The checkpoint or a record cannot be read.
    fn leave_to_rebuild(
        &mut self,
        found: &FoundLog,
        proof: &PurgeProof,
        lifetimes: &Lifetimes,
    ) -> StorageResult<Option<u64>> {
        // A tree written past the journal has rows no entry tells of, and the
        // deployment's records are settled before this.
        let mut lossy: Vec<TreeId> = self
            .open_repairs
            .iter()
            .filter(|repair| repair.is_lossy())
            .map(|repair| repair.tree)
            .filter(|id| matches!(id.scope, Scope::Namespace(_)) && journalled_whole(id.part))
            .filter(|id| !self.rebuilding.contains(id))
            .collect();
        if lossy.is_empty() {
            return Ok(None);
        }
        let Some(checkpoint) = latest_checkpoint(&checkpoint_root(self.config.data_dir()))? else {
            return Ok(None);
        };
        let own = floor_of_own(&checkpoint, |key| {
            Ok(self.records.get(key, lsm_tree::SeqNo::MAX)?)
        })?;
        if own.is_none() {
            return Ok(None);
        }
        let known = self.rebuilding.len();
        // One that still accounts for every entry keeps its own, scoped repair.
        let mut lacking = Vec::new();
        for &id in &lossy {
            let others = lossy.iter().copied().filter(|&other| other != id);
            self.rebuilding.extend(others);
            match self.judge(found, proof, lifetimes) {
                Ok(_) => {}
                Err(StorageError::CoverageUnprovable { .. }) => lacking.push(id),
                Err(e) => return Err(e),
            }
            self.rebuilding.truncate(known);
        }
        lossy = lacking;
        self.rebuilding.extend(&lossy);
        let next = match self.judge(found, proof, lifetimes) {
            Ok(next) => Some(next),
            Err(StorageError::CoverageUnprovable { .. }) => None,
            Err(e) => return Err(e),
        };
        if let Some(next) = next {
            let mut proved = true;
            for &id in &lossy {
                proved = proved && self.copy_proves(&checkpoint, id, found.entries(), next)?;
            }
            if proved {
                self.damaged.extend(lossy);
                return Ok(Some(next));
            }
        }
        self.rebuilding.truncate(known);
        Ok(None)
    }

    /// Whether `checkpoint`'s copy of tree `id` reads whole and with
    /// `entries`, all the journal holds, has every entry below `next`. Every
    /// block of the copy is read: the open changes the journal on this word,
    /// and a rebuild that then found the copy damaged would refuse a store
    /// already changed.
    ///
    /// # Errors
    ///
    /// The copy cannot be read for another reason than damage.
    fn copy_proves(
        &self,
        checkpoint: &std::path::Path,
        id: TreeId,
        entries: &[OplogEntry],
        next: u64,
    ) -> StorageResult<bool> {
        let Some(copy) = self.copy_of(checkpoint, id)? else {
            return Ok(false);
        };
        match TreeCoverage::read(&copy, Domain::Journal) {
            Ok(held) if uncovered_entry(&held, entries, (next, &[])).is_some() => Ok(false),
            Ok(_) => tree_reads_whole(
                &copy,
                &format!("the checkpoint's copy of {id}"),
                &self.opener.maintenance,
            ),
            Err(e) if e.is_data_damage() => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// `checkpoint`'s copy of tree `id`, read where it lies; `None` when it
    /// holds none or a damaged one.
    ///
    /// # Errors
    ///
    /// A file of the copy could not be read.
    fn copy_of(&self, checkpoint: &std::path::Path, id: TreeId) -> StorageResult<Option<AnyTree>> {
        if !checkpoint.join(id.dir()).is_dir() {
            return Ok(None);
        }
        match open_copy_in_place(self.config, self.opener.repair_policy, checkpoint, id) {
            Err(e) if e.is_data_damage() => {
                tracing::error!(tree = %id, error = %e, "the checkpoint's copy of a tree is damaged");
                Ok(None)
            }
            opened => opened,
        }
    }

    /// [`Self::prove_whole`] by `proof` and `lifetimes`.
    fn judge(
        &self,
        found: &FoundLog,
        proof: &PurgeProof,
        lifetimes: &Lifetimes,
    ) -> StorageResult<u64> {
        let excused = |id: TreeId, hole: &std::ops::Range<u64>| {
            if self.rebuilding.contains(&id) {
                return true;
            }
            let Scope::Namespace(namespace) = id.scope else {
                return false;
            };
            // Only the journal's beginning is ever purged.
            hole.start == 0
                && (lifetimes.dropped.contains(&namespace)
                    || lifetimes
                        .created
                        .get(&namespace)
                        .is_some_and(|&created| hole.end <= created)
                    || (hole.end <= proof.below
                        && self
                            .covered
                            .get(&id)
                            .zip(proof.sets.get(&namespace))
                            .is_some_and(|(tree, held)| held.kept_by(id.part, tree, hole.end))))
        };
        let next = crate::engine::local_journal::refuse_uncovered(
            found,
            &self.covered,
            self.tables_next(),
            excused,
        )?;
        #[cfg(feature = "columnar")]
        self.columnar.refuse_lost(
            found,
            found.entries().first().map_or(next, |first| first.index),
            proof,
            lifetimes,
        )?;
        Ok(next)
    }

    /// The declared tables that have lost their trees, by the ids of those
    /// trees: each is owed a rebuild. An open that went on without one would
    /// refuse every read of the table, its rows still where a rebuild finds
    /// them. `entries` is the whole journal, read from `dir`, of which `next`
    /// is one past the last entry applied.
    ///
    /// A table's tree, its directory entry and its first coverage record are
    /// durable before the transaction that declares it commits, so a declared
    /// table without the tree of its declaration has lost it. Judged after
    /// the replay, which brings the catalog up to the journal's end: a tree
    /// is removed behind its drop's entry, so a table still declared by then
    /// was not dropped. Nothing the open does before this removes a tree.
    ///
    /// The catalog is read only for the names of trees that are gone and of
    /// ones that name no declaration. One owed a repair itself may have lost
    /// the drop, or the declaration: those names are kept as
    /// [`ColumnarReplay::suspects`], for the repair to judge behind it.
    ///
    /// # Errors
    ///
    /// For a lost table that neither the journal, holding all since its
    /// namespace was created, nor the latest checkpoint can give back:
    /// [`StorageError::TableTreeUndeclared`] when a tree that names no
    /// declaration may hold its rows, [`StorageError::CoverageUnprovable`]
    /// when the journal lost its beginning, else
    /// [`StorageError::TreeUnrecoverable`]. Otherwise a record cannot be
    /// read.
    #[cfg(feature = "columnar")]
    fn lost_tables(
        &mut self,
        dir: &std::path::Path,
        entries: &[OplogEntry],
        next: u64,
    ) -> StorageResult<Vec<(NamespaceId, String)>> {
        use std::collections::BTreeSet;

        use crate::columnar::table_of_tree;
        use crate::engine::rebuild;

        // Trees the store is known to have had, and has no more.
        let written = self.columnar.rows.iter();
        let gone = written
            .map(|row| (row.namespace, row.table_id.as_str()))
            .chain(self.columnar.gone.iter().map(|(of, id)| (*of, id.as_str())))
            .filter(|&(namespace, id)| !self.has_table_tree(namespace, id))
            .map(|(namespace, id)| (namespace, table_of_tree(id)));
        let in_force = self.columnar.in_force.tables();
        let in_force = in_force
            .filter(|(namespace, _, table)| !self.has_table_tree(*namespace, &table.tree))
            .map(|(namespace, name, _)| (namespace, name));
        let undeclared: Vec<(NamespaceId, String)> = self
            .namespace_sets
            .iter()
            .filter_map(|(&namespace, set)| Some((namespace, set.columnar()?)))
            .flat_map(|(namespace, registry)| {
                let ids = registry.undeclared_ids().into_iter();
                ids.map(move |id| (namespace, id))
            })
            .collect();
        let candidates: BTreeSet<(NamespaceId, &str)> = gone
            .chain(in_force)
            .chain(undeclared.iter().map(|(of, id)| (*of, id.as_str())))
            .collect();

        let mut lifetimes = None;
        // Whether the journal holds all since a namespace was created: the
        // same for each of its tables.
        let mut whole: BTreeMap<NamespaceId, bool> = BTreeMap::new();
        let mut latest_checkpoint = None;
        // Its catalog of a namespace, where it is whole and this store's own.
        let mut catalogs: BTreeMap<NamespaceId, Option<AnyTree>> = BTreeMap::new();
        let mut lost = Vec::new();
        let mut suspects = Vec::new();
        for (namespace, name) in candidates {
            let (label, tree) = match self.declared_tree(namespace, name)? {
                DeclaredTree::Lost { label, tree } => (label, tree),
                DeclaredTree::CatalogOwed => {
                    suspects.push((namespace, name.to_owned()));
                    continue;
                }
                DeclaredTree::NotLost => continue,
            };
            let table = self.columnar.in_force.get(namespace, name);
            let told = table.is_some_and(|table| {
                table.label == label && table.columnar && table.unclear().is_none()
            });
            let journal_gives = told
                && match whole.get(&namespace) {
                    Some(&whole) => whole,
                    None => {
                        let held = holds_whole_history(entries, next, &mut lifetimes, namespace)?;
                        *whole.entry(namespace).or_insert(held)
                    }
                };
            if !journal_gives {
                let checkpoint = match &latest_checkpoint {
                    Some(found) => found,
                    None => {
                        let root = rebuild::checkpoint_root(self.config.data_dir());
                        &*latest_checkpoint.insert(rebuild::latest_checkpoint(&root)?)
                    }
                };
                let copied = checkpoint.as_ref().is_some_and(|checkpoint| {
                    let tables = checkpoint.join(Scope::Namespace(namespace).dir());
                    let tables = tables.join(crate::engine::scope::TABLES_DIR);
                    let dir = crate::engine::scope::table_file_name(&tree);
                    tables.join(dir).is_dir()
                });
                let mut undeclared = undeclared.iter();
                let undeclared = undeclared.any(|(of, id)| *of == namespace && id == name);
                if !copied && undeclared {
                    return Err(StorageError::TableTreeUndeclared {
                        path: self.config.data_dir().display().to_string(),
                        namespace,
                        table: name.to_owned(),
                        tree,
                    });
                }
                let declared_since = match checkpoint.as_deref().filter(|_| told && !copied) {
                    Some(checkpoint) => self.declared_since(
                        checkpoint,
                        &mut catalogs,
                        (entries, next),
                        namespace,
                        &tree,
                    )?,
                    None => false,
                };
                if !copied && !declared_since {
                    let lost = format!("{tree} columnar table of {namespace}");
                    let begins = entries.first().map_or(next, |first| first.index);
                    let unclear = table.and_then(|table| table.unclear());
                    return Err(self.unrecoverable_table(dir, lost, begins, told, unclear));
                }
            }
            lost.push((namespace, tree));
        }
        self.columnar.suspects = suspects;
        Ok(lost)
    }

    /// Whether `namespace` has the tree `id` of a table, or tells nothing of
    /// its tables' trees.
    #[cfg(feature = "columnar")]
    fn has_table_tree(&self, namespace: NamespaceId, id: &str) -> bool {
        let registry = self
            .namespace_sets
            .get(&namespace)
            .and_then(SetTrees::columnar);
        registry.is_none_or(|registry| registry.get(id).is_some())
    }

    /// What the catalog of `namespace` says of the tree of table `name`.
    ///
    /// # Errors
    ///
    /// A record cannot be read.
    #[cfg(feature = "columnar")]
    fn declared_tree(&self, namespace: NamespaceId, name: &str) -> StorageResult<DeclaredTree> {
        let set = self.namespace_sets.get(&namespace);
        let Some(schema) = set.and_then(|set| set.get(Partition::Schema)) else {
            return Ok(DeclaredTree::NotLost);
        };
        if !namespace_open::live_at(self.records, namespace, lsm_tree::SeqNo::MAX)? {
            return Ok(DeclaredTree::NotLost);
        }
        let schema_id = TreeId::namespace(namespace, Partition::Schema);
        let mut repairs = self.open_repairs.iter();
        if self.rebuilding.contains(&schema_id)
            || repairs.any(|repair| repair.tree == schema_id && repair.is_lossy())
        {
            return Ok(DeclaredTree::CatalogOwed);
        }
        let Some(label) = crate::engine::table_trees::declared_table_in(schema, name)? else {
            return Ok(DeclaredTree::NotLost);
        };
        let tree = crate::columnar::tree_id(name, label);
        let mut owed = self.columnar.rebuilding.iter();
        if self.has_table_tree(namespace, &tree)
            || owed.any(|(of, id)| *of == namespace && id.as_str() == tree)
        {
            return Ok(DeclaredTree::NotLost);
        }
        Ok(DeclaredTree::Lost { label, tree })
    }

    /// Whether table `tree` of `namespace` was declared after `checkpoint`:
    /// the entries since then hold all its rows. `catalogs` keeps the
    /// checkpoint's catalogs read so far; `journal` is the entries and one
    /// past the last applied.
    #[cfg(feature = "columnar")]
    fn declared_since(
        &self,
        checkpoint: &std::path::Path,
        catalogs: &mut BTreeMap<NamespaceId, Option<AnyTree>>,
        journal: (&[OplogEntry], u64),
        namespace: NamespaceId,
        tree: &str,
    ) -> StorageResult<bool> {
        let catalog = match catalogs.get(&namespace) {
            Some(catalog) => catalog,
            None => {
                let copy = self.catalog_of(checkpoint, namespace)?;
                &*catalogs.entry(namespace).or_insert(copy)
            }
        };
        let Some(catalog) = catalog else {
            return Ok(false);
        };
        let (entries, next) = journal;
        let untold =
            crate::engine::rebuild::rows_before_the_journal(catalog, entries, (next, &[]), tree)?;
        Ok(untold.is_none())
    }

    /// The refusal of a store whose table `lost` nothing gives back: the
    /// journal in `dir` lost the entries before `begins`, or has every one and
    /// does not tell the table's rows. `told` says it tells the declaration,
    /// `unclear` why it does not tell the rows.
    #[cfg(feature = "columnar")]
    fn unrecoverable_table(
        &self,
        dir: &std::path::Path,
        lost: String,
        begins: u64,
        told: bool,
        unclear: Option<crate::engine::rebuild::RebuildRefusal>,
    ) -> StorageError {
        use crate::engine::rebuild::RebuildRefusal;

        if begins > 0 {
            return StorageError::CoverageUnprovable {
                path: dir.display().to_string(),
                tree: lost,
                from: 0,
                to: begins,
            };
        }
        let otherwise = if told {
            RebuildRefusal::BeginningLost
        } else {
            RebuildRefusal::TableUndeclared
        };
        StorageError::TreeUnrecoverable {
            path: self.config.data_dir().display().to_string(),
            tree: lost,
            reason: unclear.unwrap_or(otherwise),
        }
    }

    /// The Schema tree of `namespace` as `checkpoint` holds it, read where it
    /// lies; `None` when it proves nothing: the checkpoint is not this
    /// store's, does not hold the namespace, or the copy is damaged.
    ///
    /// # Errors
    ///
    /// A file of the copy, or a record of the deployment, could not be read.
    #[cfg(feature = "columnar")]
    fn catalog_of(
        &self,
        checkpoint: &std::path::Path,
        namespace: NamespaceId,
    ) -> StorageResult<Option<AnyTree>> {
        let own = floor_of_own(checkpoint, |key| {
            Ok(self.records.get(key, lsm_tree::SeqNo::MAX)?)
        })?;
        let id = TreeId::namespace(namespace, Partition::Schema);
        if own.is_none() {
            return Ok(None);
        }
        let Some(copy) = self.copy_of(checkpoint, id)? else {
            return Ok(None);
        };
        let what = format!("the checkpoint's catalog of {namespace}");
        let whole = tree_reads_whole(&copy, &what, &self.opener.maintenance)?;
        Ok(whole.then_some(copy))
    }

    /// Put on disk that the trees `lost` are to be rebuilt: the repair that
    /// follows the open makes each again, or refuses the store.
    #[cfg(feature = "columnar")]
    fn owe_tables(&self, lost: &[(NamespaceId, String)]) -> StorageResult<()> {
        for (namespace, id) in lost {
            tracing::error!(
                table = %id,
                %namespace,
                "the tree of a declared table is gone; the table is to be rebuilt"
            );
            write_rebuild_intent(self.config.data_dir(), RebuildTarget::Table(*namespace, id))?;
        }
        Ok(())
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
    /// checkpoint and this journal. So is one whose record is damaged, which
    /// is noted in `damaged`. `records_owed` says the deployment's records are
    /// owed one whose intent is not on disk yet.
    fn read_coverage(&mut self, records_owed: bool) -> StorageResult<()> {
        let data_dir = self.config.data_dir();
        // A rebuild owed already keeps its intent as it is: the Schema
        // tree's holds the records the rebuild puts back.
        let intents = read_rebuild_intents(data_dir)?;
        self.owed = intents.trees;
        #[cfg(feature = "columnar")]
        self.columnar.rebuilding.extend(intents.tables);
        if records_owed {
            self.owed.push(TreeId::system(Partition::Deployment));
        }
        let system = self
            .trees
            .iter()
            .map(|(&part, tree)| (TreeId::system(part), tree));
        let namespaces = self.namespace_sets.values().flat_map(SetTrees::iter);
        for (id, tree) in system.chain(namespaces) {
            let readable = note_coverage(id, tree, &mut self.covered)?;
            if !readable && !self.owed.contains(&id) {
                self.damaged.push(id);
            }
        }
        self.rebuilding = self.owed.iter().chain(&self.damaged).copied().collect();
        #[cfg(feature = "columnar")]
        for set in self.namespace_sets.values() {
            self.columnar.read_tables(set)?;
        }
        Ok(())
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
            #[cfg(feature = "columnar")]
            self.columnar.in_force.note(entry.index, &ops);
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
                ..
            } = op
            {
                // A row of a namespace dropped since is not kept, as its
                // apply would not keep it.
                if let Some(Some(namespace)) = namespace {
                    let row = (key.clone(), value.clone());
                    self.columnar.keep_row((namespace, table_id), entry, row);
                }
                continue;
            }
            #[cfg(not(feature = "columnar"))]
            if matches!(op, OplogOp::ColumnarInsert { .. }) {
                // The partitions hold the rest of the entry; the row has no
                // copy this build knows of but the journal's.
                if namespace != Some(None) {
                    self.unapplied_from.get_or_insert(entry.index);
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
                self.rebuilding.push(tree_id);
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

/// Whether the journal `entries`, applied up to `next`, hold all there was of
/// `namespace` since it was created. `lifetimes` is what they say of every
/// namespace, read by the first that asks.
#[cfg(feature = "columnar")]
fn holds_whole_history(
    entries: &[OplogEntry],
    next: u64,
    lifetimes: &mut Option<Lifetimes>,
    namespace: NamespaceId,
) -> StorageResult<bool> {
    let lifetimes = match lifetimes {
        Some(lifetimes) => lifetimes,
        none => {
            let mut noted = Lifetimes::default();
            noted.note(entries)?;
            none.insert(noted)
        }
    };
    let held = crate::engine::rebuild::whole_history(entries, lifetimes, namespace, (next, &[]));
    Ok(held.is_ok())
}

/// Refuse a store without a journal of its own, open as `sets`, that keeps a
/// declared table in a tree that names no declaration and lacks the one that
/// does: nothing here tells whose rows the tree holds. A namespace whose
/// catalog is owed a repair, by an intent of `data_dir` or by `repairs`, tells
/// nothing yet; its tables without a tree refuse their reads.
///
/// # Errors
///
/// [`StorageError::TableTreeUndeclared`], or an intent or the catalog cannot
/// be read.
#[cfg(feature = "columnar")]
pub(super) fn refuse_undeclared_trees(
    data_dir: &std::path::Path,
    sets: &BTreeMap<NamespaceId, SetTrees>,
    repairs: &[OpenRepair],
) -> StorageResult<()> {
    let mut intents = None;
    for (&namespace, set) in sets {
        let (Some(registry), Some(schema)) = (set.columnar(), set.get(Partition::Schema)) else {
            continue;
        };
        for table in registry.undeclared_ids() {
            let id = TreeId::namespace(namespace, Partition::Schema);
            let owed = match &intents {
                Some(owed) => owed,
                None => &*intents.insert(read_rebuild_intents(data_dir)?.trees),
            };
            if owed.contains(&id)
                || repairs
                    .iter()
                    .any(|repair| repair.tree == id && repair.is_lossy())
            {
                break;
            }
            let Some(label) = crate::engine::table_trees::declared_table_in(schema, &table)? else {
                continue;
            };
            let tree = crate::columnar::tree_id(&table, label);
            if registry.get(&tree).is_none() {
                return Err(StorageError::TableTreeUndeclared {
                    path: data_dir.display().to_string(),
                    namespace,
                    table,
                    tree,
                });
            }
        }
    }
    Ok(())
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
    // that is gone was dropped, or is rebuilt whole by the repair that follows
    // (`JournalReplay::lost_tables`): its rows are not written here. A table
    // created later under the same name starts its record past every entry
    // journalled before it (`open_columnar_table`).
    let ColumnarReplay { rows, covered, .. } = columnar;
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
    for ColumnarRows {
        namespace,
        table_id,
        rows,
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
            replayed += rows.len();
            super::apply_columnar_rows(&tree, rows, ts, Some(Mark::of_journal(index)))?;
            coverage.note_table_marker(namespace, &table.1, index);
            touched.insert(table);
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
