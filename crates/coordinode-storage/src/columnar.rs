//! Native columnar block storage for `STORAGE COLUMNAR` tables.
//!
//! The columnar layout is a whole-tree property of the storage engine: a tree
//! is row-mode or columnar-mode, never a mix of block types. Each
//! `STORAGE COLUMNAR` table therefore owns its own columnar-mode tree (the
//! `table -> tree` registry that manages those trees is built on top of these
//! primitives). This module is the thin seam over the engine's columnar batch
//! ingest and projected scan: it turns CoordiNode rows into a column batch,
//! writes the batch as a columnar block, and scans columnar blocks back with
//! per-column projection and predicate push-down.
//!
//! Gated by the `columnar` feature (the lsm-tree columnar API is itself
//! feature-gated).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use coordinode_core::schema::label_id::LabelId;
use lsm_tree::config::{ColumnEncoding, ColumnEncodingPolicy};
use lsm_tree::fs::Fs;
use lsm_tree::rate_limiter::RateLimiter;
use lsm_tree::table::columnar::{
    Column, ColumnBatch, TypeTag, column_batch_to_entries, entries_to_column_batch,
};
use lsm_tree::{AnyTree, Cache, CapacityPool, Config, InternalValue, ValueType, WriteBufferBudget};

use crate::engine::coverage::{self, Domain};
use crate::engine::flush::TableTree;
use crate::error::{StorageError, StorageResult};

/// A single row to write into a columnar tree: its key and its opaque value
/// bytes. (Per-field sub-column transpose, which lets a projected scan skip
/// unreferenced fields, is layered on top once the table schema is known; the
/// base primitive stores the value as one column.)
pub struct ColumnarRow<'a> {
    /// Row key (the primary-key encoding). Must be strictly increasing across
    /// the batch in the tree's comparator order.
    pub key: &'a [u8],
    /// Opaque MessagePack-encoded value bytes for the row.
    pub value: &'a [u8],
}

/// Enable the columnar layout on a freshly-opened standard tree.
///
/// A columnar-mode tree transposes its rows to columnar blocks at flush and
/// accepts pre-transposed batches via [`write_columnar_rows`]. The flag is a
/// runtime-config property, set once right after opening the tree and before
/// any write. Idempotent.
///
/// # Errors
///
/// Returns [`StorageError::Engine`] if the tree is a blob tree (columnar ingest
/// does not support KV separation) or the runtime-config update fails.
pub fn enable_columnar(tree: &AnyTree) -> StorageResult<()> {
    match tree {
        AnyTree::Standard(t) => {
            t.update_runtime_config(|cfg| cfg.columnar = true)?;
            Ok(())
        }
        AnyTree::Blob(_) => Err(StorageError::Engine(lsm_tree::Error::FeatureUnsupported(
            "columnar layout is not supported on a blob tree",
        ))),
    }
}

/// Write `rows` to a columnar-mode tree as one columnar block.
///
/// The rows must be sorted by key in the tree's comparator order and strictly
/// increasing (no duplicate keys within the batch), and the first key must
/// follow any previously written data. Each row is written at seqno `0`; the
/// engine assigns the atomic global sequence number when the ingestion is
/// finished.
///
/// # Errors
///
/// Returns [`StorageError::Engine`] if the batch shape is invalid, the keys are
/// not strictly increasing, the tree is not columnar, or a block write fails.
pub fn write_columnar_rows(tree: &AnyTree, rows: &[ColumnarRow<'_>]) -> StorageResult<()> {
    let batch = batch_of(rows.iter().map(|row| (row.key, row.value)))?;
    let mut ingestion = tree.ingestion()?;
    ingestion.write_columnar_batch(&batch)?;
    ingestion.finish()?;
    Ok(())
}

/// The `(key, value)` rows as one column batch, each at seqno `0`.
fn batch_of<'r>(rows: impl Iterator<Item = (&'r [u8], &'r [u8])>) -> StorageResult<ColumnBatch> {
    // The entries are only the transpose's input: gone before the write
    // holds its own copies of the batch.
    let entries: Vec<InternalValue> = rows
        .map(|(key, value)| InternalValue::from_components(key, value, 0, ValueType::Value))
        .collect();
    Ok(entries_to_column_batch(&entries)?)
}

/// Replace everything `tree` holds with `rows`, sorted by key. They keep
/// seqno `0`, so every view the tree serves holds them; it serves none up to
/// the replacement until its retention floor is lowered.
///
/// The same install records that the content was replaced and, with a
/// `position`, how far in the group's log the rows stand: one past the last
/// entry they hold, and that entry's log id. A member stopped right after it
/// finds both or neither.
///
/// # Errors
///
/// As [`write_columnar_rows`].
pub(crate) fn replace_columnar_rows(
    tree: &AnyTree,
    rows: &[(Vec<u8>, Vec<u8>)],
    position: Option<(u64, &[u8])>,
) -> StorageResult<()> {
    let base = position.map(|(next, payload)| coverage::encode_base(next, payload));
    let base_key = Domain::Raft.base_key();
    let base = base.iter().map(|base| (&base_key[..], base.as_slice()));
    let (replaced, unknown_floor) = coverage::REPLACED_JUST_NOW;
    // The reserved keys sort below every row's.
    let batch = batch_of(
        base.chain(core::iter::once((&replaced[..], unknown_floor)))
            .chain(rows.iter().map(|(key, value)| (&key[..], &value[..]))),
    )?;
    let mut ingestion = tree.replacing_ingestion()?;
    ingestion.write_columnar_batch(&batch)?;
    ingestion.finish()?;
    Ok(())
}

/// Decode a stored column batch back into its `(key, value)` rows, each a copy
/// the caller owns. A reader that only visits the rows takes them out of the
/// batch as views into it instead
/// ([`column_batch_into_entries`](lsm_tree::table::columnar::column_batch_into_entries)).
///
/// # Errors
///
/// Returns [`StorageError::Engine`] if the batch is malformed.
pub fn columnar_batch_rows(batch: &ColumnBatch) -> StorageResult<Vec<(Vec<u8>, Vec<u8>)>> {
    let entries = column_batch_to_entries(batch)?;
    Ok(entries
        .into_iter()
        .map(|e| (e.key.user_key.to_vec(), e.value.to_vec()))
        .collect())
}

/// The most that `batch` and its rows, taken out of it by
/// [`column_batch_into_entries`](lsm_tree::table::columnar::column_batch_into_entries),
/// hold at any moment: the columns, which every key and every value kept whole
/// is a view into, and a slot for each row. Values kept in any other way are
/// rebuilt: beside their columns there are then the rebuilt ones, each its
/// cells and a presence bitmap, and the buffer the last of them is put
/// together in, no larger than all of them. A variable cell's length takes no
/// more than its offset in the column did.
pub(crate) fn batch_room(batch: &ColumnBatch) -> u64 {
    let size = |columns: &[Column]| -> u64 {
        columns
            .iter()
            .map(|c| (c.data.len() + c.validity.as_ref().map_or(0, Vec::len)) as u64)
            .sum()
    };
    let rows = u64::from(batch.row_count);
    let rebuilt = match batch.columns.as_slice() {
        [_, _, _, value] if value.type_tag == TypeTag::Bytes && value.validity.is_none() => 0,
        [_, _, _, values @ ..] => size(values) + rows * values.len().div_ceil(8) as u64,
        // Malformed: no row comes out of it.
        _ => 0,
    };
    size(&batch.columns) + 2 * rebuilt + rows * core::mem::size_of::<InternalValue>() as u64
}

pub(crate) use crate::engine::scope::TABLES_DIR;
use crate::engine::scope::{table_file_name, table_of_file_name};

/// A registry of per-table columnar trees, keyed by table id.
///
/// Each `STORAGE COLUMNAR` table owns one columnar-mode tree under
/// `<endpoint>/tables/<table_id>`, the id being the table's name and the
/// identity it is declared under (`name@id`). The registry opens those
/// trees lazily, creating one on first use (`CREATE TABLE`), handing back a
/// cheap `AnyTree` clone for reads/writes, and dropping the tree + its
/// directories on `DROP TABLE`. On construction it re-opens every table tree already on disk
/// so a restart recovers them, repairing one whose open fails structurally.
///
/// The open-handle map is per-process: it is a cache of `AnyTree` handles, not
/// the authoritative table set. The catalogue of which tables exist is schema
/// state (replicated); each node rebuilds its handle map from disk on open. All
/// trees share the engine's sequence-number generator and block cache so their
/// MVCC seqno line and cache budget match the rest of the engine.
pub struct ColumnarTableRegistry {
    /// The engine's filesystem backend. All directory operations and the table
    /// trees go through this, so a `MemFs`-backed engine never touches the host
    /// filesystem (a real `std::fs` write to the engine's virtual path would
    /// hit the host root and fail).
    fs: Arc<dyn Fs>,
    settings: TableTreeSettings,
    trees: Mutex<Tables>,
    /// Notified when a table's drop finishes, for the open or drop of the
    /// same name waiting on it.
    retired: Condvar,
    /// Run, with the registry unlocked, by the next drop that waited for
    /// another drop of its name, before it decides what is left to drop: the
    /// point at which tests let another caller in.
    #[cfg(test)]
    pause_after_drop_wait: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// Run by the next drop once it has closed the table's tree, before it
    /// waits for the tree to be left: the point from which no weak handle
    /// raises the tree again.
    #[cfg(test)]
    after_close: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// Run, with the registry unlocked, by the next creation that found a
    /// tree left under its name, before it removes it.
    #[cfg(test)]
    before_leftover_removal: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

/// The tables the registry holds, by tree id ([`tree_id`]): the open ones,
/// and the ids whose drop has started and not finished. A drop removes its
/// directories and series by id, so no tree of that id may exist until it is
/// done.
#[derive(Default)]
struct Tables {
    live: HashMap<String, TableEntry>,
    retiring: HashMap<String, Retirement>,
    /// The ids, live or retiring, that name a declaration ([`tree_id`]), by
    /// the name of its table.
    qualified: HashMap<String, Vec<String>>,
    /// Callers waiting for a drop to finish, for tests to see one waiting.
    #[cfg(test)]
    waiting: usize,
}

impl Tables {
    /// Hold `entry` as the open tree `id`.
    fn put(&mut self, id: &str, entry: TableEntry) {
        if let Some((table, _)) = split_tree_id(id) {
            let ids = self.qualified.entry(table.to_owned()).or_default();
            if !ids.iter().any(|known| known == id) {
                ids.push(id.to_owned());
            }
        }
        self.live.insert(id.to_owned(), entry);
    }

    /// Take the open tree `id`, if there is one, for its removal: from here
    /// until [`Self::retired`] the id belongs to the caller.
    fn begin_retire(&mut self, id: &str) -> Option<TableEntry> {
        self.retiring.insert(id.to_owned(), Retirement::Running);
        self.live.remove(id)
    }

    /// The removal of the tree `id` ended, `whole` when nothing is left.
    fn retired(&mut self, id: &str, whole: bool) {
        if !whole {
            self.retiring.insert(id.to_owned(), Retirement::Unfinished);
            return;
        }
        self.retiring.remove(id);
        if let Some((table, _)) = split_tree_id(id)
            && let Some(ids) = self.qualified.get_mut(table)
        {
            ids.retain(|known| known != id);
            if ids.is_empty() {
                self.qualified.remove(table);
            }
        }
    }

    /// The id of a tree of `table`, open or being removed, other than `but`.
    fn tree_other_than(&self, table: &str, but: Option<&str>) -> Option<String> {
        let known = |id: &str| self.live.contains_key(id) || self.retiring.contains_key(id);
        if let Some(id) = undeclared_tree_id(table)
            && Some(id) != but
            && known(id)
        {
            return Some(id.to_owned());
        }
        let ids = self.qualified.get(table)?;
        ids.iter().find(|id| Some(id.as_str()) != but).cloned()
    }

    /// Whether the outcome of a transaction creating a tree of `table` is
    /// not known here.
    fn any_undecided(&self, table: &str) -> bool {
        let ids = self.qualified.get(table).into_iter().flatten();
        ids.map(String::as_str)
            .chain(undeclared_tree_id(table))
            .filter_map(|id| self.live.get(id))
            .any(|entry| entry.undecided)
    }
}

/// Separates a table's name from the identity of its label in a tree id.
const IDENTITY_SEPARATOR: char = '@';

/// The id of the tree of the table `name` declared as `label`: what its
/// directory, journalled rows and series are named by. No two declarations of
/// a name share a label's identity, so the tree of a dropped table is never
/// taken for the one of a table declared after it.
pub(crate) fn tree_id(name: &str, label: LabelId) -> String {
    format!("{name}{IDENTITY_SEPARATOR}{label}", label = label.get())
}

/// The id of a tree of the table `name` that says nothing of which
/// declaration it is of: the name itself, or `None` for one that reads as a
/// [`tree_id`].
pub(crate) fn undeclared_tree_id(name: &str) -> Option<&str> {
    split_tree_id(name).is_none().then_some(name)
}

/// The table's name and its label's identity in a tree id that carries one.
pub(crate) fn split_tree_id(id: &str) -> Option<(&str, LabelId)> {
    let (name, digits) = id.rsplit_once(IDENTITY_SEPARATOR)?;
    let canonical = digits.bytes().all(|b| b.is_ascii_digit()) && !digits.starts_with('0');
    let label = canonical.then(|| digits.parse().ok()).flatten()?;
    Some((name, LabelId::new(label)?))
}

/// The name of the table the tree `id` belongs to.
#[must_use]
pub fn table_of_tree(id: &str) -> &str {
    split_tree_id(id).map_or(id, |(table, _)| table)
}

/// What the catalog holds under a table's name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Declared {
    /// Nothing, and it never did.
    Unbound,
    /// The name was bound, and no `STORAGE COLUMNAR` table has it now.
    NoTable,
    /// The `STORAGE COLUMNAR` table of this identity.
    Table(LabelId),
}

/// Where the drop of a table name stands.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Retirement {
    /// Running: an open or drop of the name waits for it.
    Running,
    /// Failed before its directories were gone: the name is refused to an
    /// open, which would find what is left, until a drop finishes it.
    Unfinished,
}

/// An open table: its tree and its write-pressure verdict.
struct TableEntry {
    tree: AnyTree,
    pressure: Arc<AtomicU8>,
    /// The commit timestamp the table was created at in this process; 0 for
    /// one the store held when it opened.
    created_at: u64,
    /// The transaction that created the table has not ended, or its outcome
    /// is not known here: nobody else creates a table of the name meanwhile.
    undecided: bool,
}

/// A table tree repaired while the registry opened it: its open failed
/// structurally and the block-salvaging repair rebuilt it from its tables.
#[derive(Debug)]
pub(crate) struct TableRepair {
    /// The table whose tree was repaired.
    pub(crate) table: String,
    /// The full repair outcome, lost key coverage included.
    pub(crate) report: lsm_tree::RepairReport,
}

impl TableRepair {
    /// `true` when the salvage dropped data, which a rebuild from a
    /// checkpoint plus the journal restores.
    #[must_use]
    pub(crate) fn is_lossy(&self) -> bool {
        !matches!(
            self.report.wal_replay_scope(),
            lsm_tree::WalReplayScope::TailOnly
        )
    }
}

/// What every table tree shares with the engine's partition trees.
pub(crate) struct TableTreeSettings {
    /// The namespace whose tables these are: a table is named within it, so
    /// two namespaces may each hold a table of one name.
    pub(crate) namespace: crate::engine::scope::NamespaceId,
    /// The tree config of a table, built as the engine builds a partition's
    /// (compression, level routing, sync mode, filesystem, page ECC) on the
    /// engine's sequence-number generator.
    pub(crate) config: Box<dyn Fn(&str) -> Config + Send + Sync>,
    /// Every endpoint's directory of table trees, the primary one (where a
    /// table's manifest lives) first: a table's levels can lie under each.
    pub(crate) roots: Vec<PathBuf>,
    /// The block cache every tree shares.
    pub(crate) cache: Arc<Cache>,
    /// The maintenance budget the table trees' compactions draw from.
    pub(crate) maintenance: Arc<RateLimiter>,
    /// The write buffer the table trees' unflushed bytes count toward.
    pub(crate) write_buffer: Arc<WriteBufferBudget>,
    /// The account of the room the table trees' compactions hold.
    pub(crate) capacity: Arc<CapacityPool>,
    /// How each level encodes the column pages.
    pub(crate) column_encoding: ColumnEncodingPolicy,
    /// The thresholds each table's write-pressure verdict is judged against.
    pub(crate) backpressure: lsm_tree::BackpressureThresholds,
    /// The namespace's tables' write-pressure series: a table's goes with its
    /// drop, all of them with the namespace's.
    pub(crate) metrics: Arc<crate::engine::owned_metrics::NamespaceTableSeries>,
}

impl TableTreeSettings {
    /// Plain column pages in the levels above `level`, read most while warm,
    /// and pages encoded per page from `level` down, mostly stored. A level
    /// past the last one a tree has never encodes.
    pub(crate) fn column_encoding_from(level: u8) -> ColumnEncodingPolicy {
        if level >= 7 {
            return ColumnEncodingPolicy::all(ColumnEncoding::Plain);
        }
        let mut policy = vec![ColumnEncoding::Plain; usize::from(level)];
        policy.push(ColumnEncoding::Auto);
        ColumnEncodingPolicy::new(policy)
    }
}

impl ColumnarTableRegistry {
    /// Open the registry on `fs`, re-opening every table tree already present
    /// on disk (restart recovery) with the trees `settings` describes. A tree
    /// whose open fails structurally (a lost manifest pointer, a corrupt
    /// version log) is repaired by block salvage instead of failing the open;
    /// the repairs are returned with the registry.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Engine`] if the primary directory cannot be
    /// created or read, or an existing table tree fails to open and cannot be
    /// repaired.
    pub(crate) fn open(
        fs: Arc<dyn Fs>,
        settings: TableTreeSettings,
    ) -> StorageResult<(Self, Vec<TableRepair>)> {
        let primary = settings
            .roots
            .first()
            .cloned()
            .ok_or_else(|| StorageError::InvalidConfig("no table directory".into()))?;
        fs.create_dir_all(&primary).map_err(lsm_tree::Error::from)?;
        let registry = Self {
            fs,
            settings,
            trees: Mutex::new(Tables::default()),
            retired: Condvar::new(),
            #[cfg(test)]
            pause_after_drop_wait: Mutex::new(None),
            #[cfg(test)]
            after_close: Mutex::new(None),
            #[cfg(test)]
            before_leftover_removal: Mutex::new(None),
        };
        let mut trees = Tables::default();
        let mut repairs = Vec::new();
        for entry in registry
            .fs
            .read_dir(&primary)
            .map_err(lsm_tree::Error::from)?
        {
            if !entry.is_dir {
                continue;
            }
            let Some(id) = table_of_file_name(&entry.file_name) else {
                tracing::warn!(
                    dir = %primary.join(&entry.file_name).display(),
                    "a directory no table is kept in is left alone"
                );
                continue;
            };
            let (tree, repair) = registry.open_tree(&id)?;
            if let Some(report) = repair {
                tracing::warn!(
                    table = %id,
                    recovered = report.recovered,
                    salvaged = report.salvaged,
                    scope = ?report.wal_replay_scope(),
                    "columnar table tree structurally repaired at open"
                );
                repairs.push(TableRepair {
                    table: id.clone(),
                    report,
                });
            }
            trees.put(&id, TableEntry::new(tree, 0));
        }
        *registry.lock() = trees;
        Ok((registry, repairs))
    }

    /// The registry's tables, locked.
    fn lock(&self) -> std::sync::MutexGuard<'_, Tables> {
        self.trees.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wait, releasing `tables`, until a drop finishes.
    fn wait_retired<'a>(
        &self,
        tables: std::sync::MutexGuard<'a, Tables>,
    ) -> std::sync::MutexGuard<'a, Tables> {
        #[cfg(test)]
        let tables = {
            let mut tables = tables;
            tables.waiting += 1;
            tables
        };
        let tables = self
            .retired
            .wait(tables)
            .unwrap_or_else(PoisonError::into_inner);
        #[cfg(test)]
        let tables = {
            let mut tables = tables;
            tables.waiting -= 1;
            tables
        };
        tables
    }

    /// Whether the drop of `table_id` is running, and how many callers wait
    /// for a drop to finish.
    #[cfg(test)]
    pub(crate) fn retirement_state(&self, table_id: &str) -> (bool, usize) {
        let tables = self.lock();
        (
            tables.retiring.get(table_id) == Some(&Retirement::Running),
            tables.waiting,
        )
    }

    /// Open (creating if absent) the columnar-mode tree of `table_id` with
    /// the table settings, repairing it by block salvage if its open fails
    /// structurally.
    fn open_tree(
        &self,
        table_id: &str,
    ) -> StorageResult<(AnyTree, Option<lsm_tree::RepairReport>)> {
        let settings = &self.settings;
        let (tree, repair) = (settings.config)(table_id)
            .use_cache(Arc::clone(&settings.cache))
            .compaction_rate_limiter(Arc::clone(&settings.maintenance))
            .write_buffer_budget(Arc::clone(&settings.write_buffer))
            .compaction_capacity(Arc::clone(&settings.capacity))
            .column_encoding_policy(settings.column_encoding.clone())
            .open_or_repair(lsm_tree::RepairPolicy::default().salvage(true))?;
        enable_columnar(&tree)?;
        if let AnyTree::Standard(t) = &tree {
            t.update_runtime_config(|cfg| cfg.backpressure = settings.backpressure)?;
        }
        Ok((tree, repair))
    }

    /// Return the columnar tree for `table_id`, creating + opening it on first
    /// use. Subsequent calls hand back a clone of the same handle.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Engine`] if the tree cannot be opened.
    #[cfg(test)]
    pub(crate) fn create_or_open(&self, table_id: &str) -> StorageResult<AnyTree> {
        self.create_or_open_with(table_id, 0, |_| Ok(()))
    }

    /// Open or create the table's tree, running `on_create` on a tree it had to
    /// create, before any other caller can reach the table: the registry lock
    /// is held throughout, so whatever `on_create` records about the new table
    /// is in place before its first write.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Engine`] if the tree cannot be opened, or the
    /// error `on_create` returns (the table is then not registered). A tree
    /// it creates is stamped `created_at`: a tree made in a table's place (a
    /// rebuild) keeps the stamp of the table it stands for.
    pub(crate) fn create_or_open_with(
        &self,
        table_id: &str,
        created_at: u64,
        on_create: impl FnOnce(&AnyTree) -> StorageResult<()>,
    ) -> StorageResult<AnyTree> {
        self.open_judged(table_id, || created_at, on_create)
            .map(|(tree, _, _)| tree)
    }

    /// [`Self::create_or_open_with`], with the table's write-pressure tier
    /// (see [`Self::pressure`]) and the stamp of its tree
    /// ([`Self::get_stamped`]) read under the same lock: what a write to the
    /// table needs, for one lookup, and the identity of the tree it got. A
    /// table created here is stamped with `created_at()`, asked only then.
    pub(crate) fn open_judged(
        &self,
        table_id: &str,
        created_at: impl FnOnce() -> u64,
        on_create: impl FnOnce(&AnyTree) -> StorageResult<()>,
    ) -> StorageResult<(AnyTree, u8, u64)> {
        let mut tables = self.lock();
        loop {
            if let Some(entry) = tables.live.get(table_id) {
                return Ok((
                    entry.tree.clone(),
                    entry.pressure.load(Ordering::Relaxed),
                    entry.created_at,
                ));
            }
            match tables.retiring.get(table_id) {
                None => break,
                // The drop of the name would remove the new table's
                // directory and series: wait for it.
                Some(Retirement::Running) => tables = self.wait_retired(tables),
                Some(Retirement::Unfinished) => {
                    return Err(StorageError::Io(format!(
                        "table {table_id} is not created: its drop did not finish removing \
                         its directories; drop it again"
                    )));
                }
            }
        }
        let entry = self.new_table(table_id, created_at, on_create)?;
        let (tree, created_at) = (entry.tree.clone(), entry.created_at);
        tables.put(table_id, entry);
        Ok((tree, 0, created_at))
    }

    /// The entry of a table whose tree is made here, its caller holding the
    /// registry's lock.
    fn new_table(
        &self,
        table_id: &str,
        created_at: impl FnOnce() -> u64,
        on_create: impl FnOnce(&AnyTree) -> StorageResult<()>,
    ) -> StorageResult<TableEntry> {
        // A new table's directory holds no tree to repair, and the monitor
        // has not judged it.
        let (tree, _) = self.open_tree(table_id)?;
        on_create(&tree)?;
        Ok(TableEntry::new(tree, created_at()))
    }

    /// Create the tree `table_id` ([`tree_id`]) for a transaction declaring
    /// its table, and return its stamp. The tree is the transaction's until
    /// [`Self::decide`] or [`Self::drop_stamped`] ends that: no other
    /// transaction creates one for the table's name meanwhile. `replaces` is
    /// the tree of the table the same transaction drops, with the identity
    /// that table has: it stays as it is, for the commit may be refused.
    /// `declared` tells the identity a table of the name is declared under
    /// now.
    ///
    /// Any other tree of the name, when no table is declared under it but
    /// the one replaced, was left by a drop that committed and did not get to
    /// remove it, or by a creation cut short: it is removed first, so none of
    /// its rows show in the new table.
    ///
    /// # Errors
    ///
    /// [`StorageError::Conflict`] when a table of the name is declared
    /// already, one other than the table to replace included, another
    /// transaction creating one is undecided, or the tree to replace is gone;
    /// as [`Self::create_or_open_with`] and [`Self::drop_table`] otherwise.
    pub(crate) fn create_undecided(
        &self,
        table_id: &str,
        replaces: Option<(&str, LabelId)>,
        declared: impl Fn() -> StorageResult<Option<LabelId>>,
        created_at: impl FnOnce() -> u64,
        on_create: impl FnOnce(&AnyTree) -> StorageResult<()>,
    ) -> StorageResult<u64> {
        let table = table_of_tree(table_id);
        let mut tables = self.lock();
        loop {
            // The catalog is asked with the lock held: a creation is declared
            // before it stops being undecided.
            if let Some((old, label)) = replaces
                && (!tables.live.contains_key(old) || declared()? != Some(label))
            {
                // Another transaction dropped or replaced that table: its own
                // tree of the name is in force, whoever's still stands.
                return Err(StorageError::Conflict);
            }
            let Some(other) = tables.tree_other_than(table, replaces.map(|(old, _)| old)) else {
                break;
            };
            match tables.live.get(&other) {
                Some(entry) if entry.undecided || (replaces.is_none() && declared()?.is_some()) => {
                    return Err(StorageError::Conflict);
                }
                None if tables.retiring.get(&other) == Some(&Retirement::Running) => {
                    tables = self.wait_retired(tables);
                    continue;
                }
                _ => {}
            }
            // Taken before the lock is given back: whoever creates the table
            // next waits for this removal, which never reaches their tree.
            let left = tables.begin_retire(&other);
            drop(tables);
            #[cfg(test)]
            {
                let hook = self
                    .before_leftover_removal
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take();
                if let Some(hook) = hook {
                    hook();
                }
            }
            self.finish_retire(&other, left)?;
            tables = self.lock();
        }
        let mut entry = self.new_table(table_id, created_at, on_create)?;
        entry.undecided = true;
        let created_at = entry.created_at;
        tables.put(table_id, entry);
        Ok(created_at)
    }

    /// [`Self::create_undecided`] on a member of a group. The other trees of
    /// the name stay:
    /// the log may still be applied again from before the drop of their table,
    /// so they go once the drop is on disk ([`Self::remove_left`]).
    ///
    /// # Errors
    ///
    /// As [`Self::create_undecided`].
    pub(crate) fn create_beside(
        &self,
        table_id: &str,
        replaces: Option<(&str, LabelId)>,
        declared: impl Fn() -> StorageResult<Option<LabelId>>,
        created_at: impl FnOnce() -> u64,
        on_create: impl FnOnce(&AnyTree) -> StorageResult<()>,
    ) -> StorageResult<u64> {
        let tables = self.lock();
        // The catalog is asked with the lock held: a creation is declared
        // before it stops being undecided.
        let in_the_way = declared()? != replaces.map(|(_, label)| label)
            || replaces.is_some_and(|(old, _)| !tables.live.contains_key(old))
            || tables.any_undecided(table_of_tree(table_id));
        if in_the_way {
            return Err(StorageError::Conflict);
        }
        self.put_undecided(tables, table_id, created_at, on_create)
    }

    /// Have the tree `table_id` of a table whose declaration is being
    /// applied, undecided until [`Self::decide`]: the one its transaction
    /// made here, one an earlier apply of the entry left, or a new one.
    ///
    /// # Errors
    ///
    /// As [`Self::create_or_open_with`] and [`Self::drop_table`].
    pub(crate) fn provide(
        &self,
        table_id: &str,
        created_at: impl FnOnce() -> u64,
        on_create: impl FnOnce(&AnyTree) -> StorageResult<()>,
    ) -> StorageResult<u64> {
        self.put_undecided(self.lock(), table_id, created_at, on_create)
    }

    /// Have the tree `table_id`, undecided, and return its stamp. One found
    /// decided is stamped anew: whoever took it for a tree left behind no
    /// longer means it.
    fn put_undecided<'a>(
        &'a self,
        mut tables: std::sync::MutexGuard<'a, Tables>,
        table_id: &str,
        created_at: impl FnOnce() -> u64,
        on_create: impl FnOnce(&AnyTree) -> StorageResult<()>,
    ) -> StorageResult<u64> {
        loop {
            match tables.retiring.get(table_id) {
                None => break,
                Some(Retirement::Running) => tables = self.wait_retired(tables),
                Some(Retirement::Unfinished) => {
                    let left = tables.begin_retire(table_id);
                    drop(tables);
                    self.finish_retire(table_id, left)?;
                    tables = self.lock();
                }
            }
        }
        if let Some(entry) = tables.live.get_mut(table_id) {
            if !entry.undecided {
                entry.undecided = true;
                entry.created_at = created_at();
            }
            return Ok(entry.created_at);
        }
        let mut entry = self.new_table(table_id, created_at, on_create)?;
        entry.undecided = true;
        let created_at = entry.created_at;
        tables.put(table_id, entry);
        Ok(created_at)
    }

    /// Remove the tree `table_id` stamped `stamp`, which [`Self::left_over`]
    /// named, unless its table is being declared since.
    ///
    /// # Errors
    ///
    /// As [`Self::drop_table`].
    pub(crate) fn remove_left(&self, table_id: &str, stamp: u64) -> StorageResult<()> {
        self.drop_judged(table_id, |live| {
            live.is_some_and(|entry| entry.created_at == stamp && !entry.undecided)
        })
    }

    /// The trees of the table name `table` that no transaction holds, with
    /// their stamps.
    pub(crate) fn decided(&self, table: &str) -> Vec<(String, u64)> {
        let tables = self.lock();
        let ids = tables.qualified.get(table).into_iter().flatten();
        ids.map(String::as_str)
            .chain(undeclared_tree_id(table))
            .filter_map(|id| Some((id, tables.live.get(id)?)))
            .filter(|(_, entry)| !entry.undecided)
            .map(|(id, entry)| (id.to_owned(), entry.created_at))
            .collect()
    }

    /// The trees, with their stamps, that a crash left of tables dropped or
    /// replaced, `declared` telling what the catalog holds under a name. A
    /// table whose own tree is not here keeps every tree of its name, and so
    /// does a name the catalog never bound.
    ///
    /// # Errors
    ///
    /// The one `declared` returns.
    pub(crate) fn left_over(
        &self,
        declared: impl Fn(&str) -> StorageResult<Declared>,
    ) -> StorageResult<Vec<(String, u64)>> {
        let names: std::collections::BTreeSet<String> = self
            .lock()
            .live
            .keys()
            .map(|id| table_of_tree(id).to_owned())
            .collect();
        let mut left = Vec::new();
        for name in names {
            // Before the catalog is asked: a table created since is not among
            // them.
            let trees = self.decided(&name);
            let in_force = match declared(&name)? {
                Declared::Unbound => continue,
                Declared::NoTable => None,
                Declared::Table(label) => {
                    let id = tree_id(&name, label);
                    if self.get(&id).is_none() {
                        continue;
                    }
                    Some(id)
                }
            };
            left.extend(
                trees
                    .into_iter()
                    .filter(|(id, _)| in_force.as_deref() != Some(id)),
            );
        }
        Ok(left)
    }

    /// The transaction that created the tree of `table_id` stamped `stamp`
    /// has declared the table.
    pub(crate) fn decide(&self, table_id: &str, stamp: u64) {
        if let Some(entry) = self.lock().live.get_mut(table_id)
            && entry.created_at == stamp
        {
            entry.undecided = false;
        }
    }

    /// The stamp of the tree of `table_id` ([`Self::get_stamped`]).
    pub(crate) fn stamp(&self, table_id: &str) -> Option<u64> {
        self.lock().live.get(table_id).map(|entry| entry.created_at)
    }

    /// The tree of `table_id`, its write-pressure tier and the timestamp it
    /// was created at in this process (0 for a table the store held when it
    /// opened, older than every snapshot read since); `None` when there is no
    /// such table.
    pub(crate) fn get_stamped(&self, table_id: &str) -> Option<(AnyTree, u8, u64)> {
        self.lock().live.get(table_id).map(|entry| {
            (
                entry.tree.clone(),
                entry.pressure.load(Ordering::Relaxed),
                entry.created_at,
            )
        })
    }

    /// Run `work` on the tree of `table_id` while the table lives, as its
    /// scheduled flushes and compactions run: a drop waits for it, and
    /// `None` when there is no such table or its drop has taken it.
    pub(crate) fn with_live<T>(
        &self,
        table_id: &str,
        work: impl FnOnce(&AnyTree) -> T,
    ) -> Option<T> {
        let tree = self.get(table_id)?;
        Some(work(&tree))
    }

    /// Return the open columnar tree for `table_id`, or `None` if no such table
    /// is registered.
    pub fn get(&self, table_id: &str) -> Option<AnyTree> {
        self.lock()
            .live
            .get(table_id)
            .map(|entry| entry.tree.clone())
    }

    /// The write-pressure tier (0/1/2 = none/slowdown/stop) the compaction
    /// monitor last latched for `table_id`; 0 for a table it has not judged.
    pub(crate) fn pressure(&self, table_id: &str) -> u8 {
        self.lock()
            .live
            .get(table_id)
            .map_or(0, |entry| entry.pressure.load(Ordering::Relaxed))
    }

    /// Drop a table: close its tree and delete its directory under every
    /// endpoint once nothing of the tree is left. Whatever holds the tree (a
    /// running flush, compaction or statement) is waited for, and a request
    /// still queued finds the table gone and does nothing, so nothing writes
    /// into a directory the drop removed. The caller must hold no handle of
    /// the table's tree itself: the drop would wait for it. Until the
    /// drop is done no table of the name can be opened or created, so its
    /// removal by name never reaches a table created again under it; a drop
    /// that fails leaves the name refused until a drop of it finishes.
    /// A drop that finds another drop of the name running drops the same
    /// table: it waits for that drop and returns, taking over only a removal
    /// left unfinished, never a table created under the name after it.
    /// Idempotent — dropping an unknown table removes nothing and succeeds.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError::Engine`] if a directory removal fails.
    pub fn drop_table(&self, table_id: &str) -> StorageResult<()> {
        self.drop_judged(table_id, |_| true)
    }

    /// [`Self::drop_table`] for the table whose tree is stamped `stamp`
    /// ([`Self::get_stamped`]) alone: one created under the name since stays.
    ///
    /// # Errors
    ///
    /// As [`Self::drop_table`].
    pub(crate) fn drop_stamped(&self, table_id: &str, stamp: u64) -> StorageResult<()> {
        self.drop_judged(table_id, |live| {
            live.is_some_and(|entry| entry.created_at == stamp)
        })
    }

    /// [`Self::drop_table`] when `is_meant` answers for what is open under
    /// the name, once no drop of it is running.
    fn drop_judged(
        &self,
        table_id: &str,
        is_meant: impl FnOnce(Option<&TableEntry>) -> bool,
    ) -> StorageResult<()> {
        let entry = {
            let mut tables = self.lock();
            if tables.retiring.get(table_id) == Some(&Retirement::Running) {
                while tables.retiring.get(table_id) == Some(&Retirement::Running) {
                    tables = self.wait_retired(tables);
                }
                #[cfg(test)]
                {
                    let pause = self
                        .pause_after_drop_wait
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .take();
                    if let Some(pause) = pause {
                        drop(tables);
                        pause();
                        tables = self.lock();
                    }
                }
                if !tables.retiring.contains_key(table_id) {
                    // That drop removed the table; whatever is under the
                    // name now came after both drops.
                    return Ok(());
                }
            }
            if !is_meant(tables.live.get(table_id)) {
                return Ok(());
            }
            tables.begin_retire(table_id)
        };
        self.finish_retire(table_id, entry)
    }

    /// Remove what [`Tables::begin_retire`] took, and let those waiting for
    /// the id go on.
    fn finish_retire(&self, table_id: &str, entry: Option<TableEntry>) -> StorageResult<()> {
        let outcome = self.retire(table_id, entry);
        self.lock().retired(table_id, outcome.is_ok());
        self.retired.notify_all();
        outcome
    }

    /// Close the tree of a dropped table `entry`, if it was open, and remove
    /// its series and directories once it has closed. The caller holds the
    /// name retiring.
    fn retire(&self, table_id: &str, entry: Option<TableEntry>) -> StorageResult<()> {
        if let Some(entry) = entry {
            // From here no weak handle raises the tree again; once the work
            // holding it ends, its file pool and deleter are gone too, so
            // nothing writes the folder any more. A monitor pass that set
            // the series did so holding the tree, before it closed.
            let closing = entry.tree.close();
            #[cfg(test)]
            {
                let hook = self
                    .after_close
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take();
                if let Some(hook) = hook {
                    hook();
                }
            }
            closing.wait();
            self.settings.metrics.remove(table_id);
        }
        let dir = table_file_name(table_id);
        for root in &self.settings.roots {
            match self.fs.remove_dir_all(&root.join(&dir)) {
                Ok(()) => {}
                // A table that was never written there has no directory.
                Err(e) if e.kind() == lsm_tree::io::ErrorKind::NotFound => {}
                Err(e) => return Err(StorageError::Engine(e.into())),
            }
        }
        Ok(())
    }

    /// Close every table's tree, keeping its directory: the namespace these
    /// tables belong to is going idle and is opened again from disk. The
    /// caller flushed them and holds the namespace closed meanwhile, so
    /// nothing writes them; the signals report when each tree no longer
    /// touches its directory.
    pub(crate) fn close_all(&self) -> Vec<lsm_tree::TreeClose> {
        let mut tables = self.lock();
        tables.qualified.clear();
        tables
            .live
            .drain()
            .map(|(_, entry)| entry.tree.close())
            .collect()
    }

    /// Highest LSM seqno across every registered columnar tree, or `None` if no
    /// table has any persisted data. Used at open time to bump the engine's
    /// shared sequence-number generator past columnar writes (the partition-tree
    /// restore alone would miss a columnar-only workload's seqno line).
    pub fn max_highest_seqno(&self) -> Option<u64> {
        use lsm_tree::AbstractTree;
        self.lock()
            .live
            .values()
            .filter_map(|entry| entry.tree.get_highest_seqno())
            .max()
    }

    /// Every registered table with its tree handle and verdict, unordered.
    pub(crate) fn trees(&self) -> Vec<TableTree> {
        use lsm_tree::AbstractTree;
        self.lock()
            .live
            .iter()
            .map(|(id, entry)| TableTree {
                namespace: self.settings.namespace,
                id: id.clone(),
                tree_id: entry.tree.id(),
                tree: entry.tree.downgrade(),
                pressure: Arc::clone(&entry.pressure),
                metrics: Arc::clone(&self.settings.metrics),
            })
            .collect()
    }

    /// Sorted list of currently-registered table ids.
    pub fn table_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.lock().live.keys().cloned().collect();
        ids.sort();
        ids
    }

    /// The ids among them that name no declaration ([`undeclared_tree_id`]).
    pub(crate) fn undeclared_ids(&self) -> Vec<String> {
        let tables = self.lock();
        let ids = tables.live.keys();
        ids.filter(|id| undeclared_tree_id(id).is_some())
            .cloned()
            .collect()
    }
}

impl TableEntry {
    /// A live table the compaction monitor has not judged yet, created at
    /// `created_at`.
    fn new(tree: AnyTree, created_at: u64) -> Self {
        Self {
            tree,
            pressure: Arc::new(AtomicU8::new(0)),
            created_at,
            undecided: false,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
