//! Rebuilding a damaged tree from a checkpoint plus the journal.
//!
//! A rebuild installs only a state it can prove: the history the checkpoint's
//! copy of the tree holds, each version at its original seqno, and the
//! journal entries that copy lacks, each at its own commit timestamp. When the
//! checkpoint and the journal cannot prove the tree's state, the rebuild is
//! refused and the tree is left as it was.

use std::path::{Path, PathBuf};

#[cfg(feature = "columnar")]
use lsm_tree::AbstractTree as _;
use lsm_tree::{AnyTree, ScanSinceEvent};

use crate::engine::closed_sets::Lifetimes;
use crate::engine::coverage::TreeCoverage;
use crate::engine::oplog_journal::JournalHold;
#[cfg(feature = "columnar")]
use crate::engine::oplog_journal::op_partition;
use crate::engine::partition::Partition;
use crate::engine::scope::NamespaceId;
use crate::error::{StorageError, StorageResult};
use crate::oplog::entry::OplogEntry;
#[cfg(feature = "columnar")]
use crate::oplog::entry::OplogOp;

/// The name of a checkpoint directory is its index behind this prefix,
/// zero-padded, so name order is age order.
pub const CHECKPOINT_PREFIX: &str = "ckpt-";

/// Where a store under `data_dir` keeps its checkpoints: the bases a rebuild
/// starts from, at the store's open as later.
#[must_use]
pub fn checkpoint_root(data_dir: &Path) -> PathBuf {
    data_dir.join("checkpoints")
}

/// The checkpoint directories under `root`, oldest first, with their index.
///
/// # Errors
///
/// `root` exists and cannot be listed.
pub fn checkpoint_dirs(root: &Path) -> StorageResult<Vec<(u64, PathBuf)>> {
    // no-std: StoragePort trait, caller-injected
    let entries = match std::fs::read_dir(root) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(StorageError::Io(format!(
                "read checkpoint root {root:?}: {e}"
            )));
        }
    };
    let mut dirs: Vec<(u64, PathBuf)> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let index = path
                .file_name()?
                .to_str()?
                .strip_prefix(CHECKPOINT_PREFIX)?
                .parse()
                .ok()?;
            Some((index, path))
        })
        .collect();
    dirs.sort_by_key(|(index, _)| *index);
    Ok(dirs)
}

/// The newest checkpoint under `root`, if any.
///
/// # Errors
///
/// `root` exists and cannot be listed.
pub fn latest_checkpoint(root: &Path) -> StorageResult<Option<PathBuf>> {
    Ok(checkpoint_dirs(root)?.pop().map(|(_, path)| path))
}

/// The outcome of rebuilding a partition or a `STORAGE COLUMNAR` table from a
/// checkpoint plus the journal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rebuild {
    /// The tree was rebuilt.
    Rebuilt {
        /// Versions, merge operands and deletions copied from the
        /// checkpoint at their original seqnos.
        versions: usize,
        /// Journal entries replayed into the tree at their own timestamps.
        replayed: usize,
        /// How much of the tree was restored, which may be more than the
        /// caller asked for.
        extent: RebuildExtent,
    },
    /// Nothing was changed: the checkpoint and the journal cannot prove the
    /// tree's state, and an unproved state is never installed.
    Refused(RebuildRefusal),
}

/// How much of a tree a rebuild restored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RebuildExtent {
    /// All of it, wherever in it the loss was.
    Whole,
    /// The key ranges the loss was known to lie in, the rest left alone.
    Ranges,
}

/// Why a rebuild was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RebuildRefusal {
    /// The checkpoint holds no copy of the table. A table created after the
    /// checkpoint and a table whose section is missing look the same, and the
    /// second must not become an empty table.
    MissingFromCheckpoint,
    /// The engine keeps no journal, so what was applied after the checkpoint
    /// cannot be replayed.
    NoJournal,
    /// The checkpoint's copy of the tree opened only by a repair that dropped
    /// data, or holds a damaged block: what survived of it is not the copy.
    CheckpointDamaged,
    /// Journal entry `index` is applied, but neither the checkpoint's copy of
    /// the tree nor the journal suffix holds it.
    UncoveredEntry {
        /// The first such entry.
        index: u64,
    },
    /// The journal suffix changes the table's catalog entry at entry `index`:
    /// a DROP and a re-create under the same name may stand between the
    /// checkpoint's table and the live one.
    CatalogChanged {
        /// The first entry changing it.
        index: u64,
    },
    /// The records this member keeps of its own in the tree (its routes,
    /// its consensus state, its closure ledger) were lost, or cannot be
    /// shown intact, and nothing else holds them.
    LocalStateLost,
    /// The checkpoint belongs to a store of another deployment than the
    /// records this member keeps name.
    OtherDeployment,
    /// The journal does not hold the entry the tree's history begins at (the
    /// creation of its namespace), so what it holds may be a part of it.
    BeginningLost,
    /// The tree holds content that is written past the journal, or records of
    /// the whole deployment, whose history has no beginning in it.
    NotJournalled,
    /// The journal does not say which table the rows under this name are of:
    /// it holds no readable declaration in force that the tree belongs to.
    TableUndeclared,
    /// A row the store's records name is whole neither in the tree nor in
    /// the checkpoint, and it was written past the journal.
    ContentLost,
    /// The records that say what the tree must hold are not whole
    /// themselves: their own tree was refused.
    RecordsLost,
}

impl core::fmt::Display for RebuildRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::MissingFromCheckpoint => f.write_str("the checkpoint holds no copy of the table"),
            Self::NoJournal => f.write_str("no journal to replay the entries after the checkpoint"),
            Self::CheckpointDamaged => f.write_str("the checkpoint's copy is damaged"),
            Self::UncoveredEntry { index } => write!(
                f,
                "journal entry {index} is applied but neither the checkpoint nor the journal holds it"
            ),
            Self::CatalogChanged { index } => write!(
                f,
                "journal entry {index} changes the table's catalog entry after the checkpoint"
            ),
            Self::OtherDeployment => {
                f.write_str("the checkpoint belongs to a store of another deployment")
            }
            Self::LocalStateLost => f.write_str(
                "the member's own records in the tree cannot be shown intact and nothing else \
                 holds them",
            ),
            Self::BeginningLost => {
                f.write_str("the journal no longer holds the beginning of the tree's history")
            }
            Self::NotJournalled => {
                f.write_str("the journal does not hold all that is written to the tree")
            }
            Self::TableUndeclared => {
                f.write_str("the journal does not say which table the rows of this name are of")
            }
            Self::ContentLost => f.write_str(
                "content written past the journal is whole neither in the tree nor in the \
                 checkpoint",
            ),
            Self::RecordsLost => {
                f.write_str("the records that say what the tree must hold were not recovered")
            }
        }
    }
}

/// All a store's own journal holds, read once for every tree rebuilt from it
/// alone. No purge removes any of it while this lives.
pub struct RetainedJournal {
    /// In the order of their indices.
    entries: Vec<OplogEntry>,
    lifetimes: Lifetimes,
    _hold: JournalHold,
}

impl RetainedJournal {
    /// Over `entries`, every one the journal holds, kept there by `hold`.
    ///
    /// # Errors
    ///
    /// An entry does not decode.
    pub(crate) fn new(entries: Vec<OplogEntry>, hold: JournalHold) -> StorageResult<Self> {
        let mut lifetimes = Lifetimes::default();
        lifetimes.note(&entries)?;
        Ok(Self {
            entries,
            lifetimes,
            _hold: hold,
        })
    }

    /// The entries from the one that created `namespace`, before which nothing
    /// was written to its trees; `None` when the journal does not hold it.
    /// Whether they are all there is another question
    /// ([`uncovered_from`]).
    pub(crate) fn since_creation(&self, namespace: NamespaceId) -> Option<&[OplogEntry]> {
        let created = *self.lifetimes.created.get(&namespace)?;
        let at = self
            .entries
            .binary_search_by_key(&created, |entry| entry.index)
            .ok()?;
        Some(&self.entries[at..])
    }
}

/// Whether every write to a tree of `partition` in a store with a journal of
/// its own goes through that journal, from the creation of its namespace on.
/// The payloads of blobs and the retained vectors are written to their trees
/// alone; the deployment's trees belong to no namespace.
pub(crate) fn journalled_whole(partition: Partition) -> bool {
    !partition.is_deployment() && !written_past_journal(partition)
}

/// Whether the rows of `partition` are written to its tree alone: no journal
/// entry names them, so no count of entries tells which of them a copy lacks.
pub(crate) fn written_past_journal(partition: Partition) -> bool {
    matches!(partition, Partition::Blob | Partition::VectorF32)
}

/// Whether `err` says the bytes read are damaged, rather than that they could
/// not be read now.
pub(crate) fn names_damage(err: &lsm_tree::Error) -> bool {
    use lsm_tree::Error;
    matches!(
        err,
        Error::ChecksumMismatch { .. }
            | Error::HeaderCrcMismatch { .. }
            | Error::PageEccUnrecoverable { .. }
            | Error::Decompress(_)
            | Error::InvalidTag(_)
            | Error::InvalidTrailer
            | Error::InvalidHeader(_)
    )
}

/// The first applied journal entry that neither the checkpoint's copy of a
/// tree (coverage `held`) nor the journal `suffix` holds. `applied` is the
/// engine's applied set: its contiguous prefix and the indices above it. A
/// purged or unread stretch of the journal is lost data, not an empty one.
pub(crate) fn uncovered_entry<'j>(
    held: &TreeCoverage,
    suffix: impl IntoIterator<Item = &'j OplogEntry>,
    applied: (u64, &[u64]),
) -> Option<RebuildRefusal> {
    let from = held.base().map_or(0, |(base, _)| base);
    uncovered_from(from, held, suffix, applied)
}

/// [`uncovered_entry`] among the entries from `from` on, where the tree's
/// history begins, or below which `held` needs no proof.
pub(crate) fn uncovered_from<'j>(
    from: u64,
    held: &TreeCoverage,
    suffix: impl IntoIterator<Item = &'j OplogEntry>,
    applied: (u64, &[u64]),
) -> Option<RebuildRefusal> {
    let mut in_suffix: Vec<u64> = suffix.into_iter().map(|e| e.index).collect();
    in_suffix.sort_unstable();
    let (next, above) = applied;
    let covered = |index: u64| held.contains(index, 0) || in_suffix.binary_search(&index).is_ok();
    (from..next)
        .chain(above.iter().copied())
        .find(|&index| !covered(index))
        .map(|index| RebuildRefusal::UncoveredEntry { index })
}

/// The first entry of `suffix` the checkpoint's schema partition (coverage
/// `catalog_held`) does not hold that writes one of `catalog_keys`.
///
/// # Errors
///
/// An entry's ops do not decode.
#[cfg(feature = "columnar")]
pub(crate) fn catalog_change(
    catalog_held: &TreeCoverage,
    suffix: &[OplogEntry],
    catalog_keys: &[Vec<u8>],
) -> StorageResult<Option<RebuildRefusal>> {
    for entry in suffix {
        if catalog_held.contains(entry.index, 0) {
            continue;
        }
        for op in crate::oplog::convert::resolve_entry_ops(&entry.ops)?.iter() {
            if op_partition(op) != Some(Partition::Schema) {
                continue;
            }
            let touched = match op {
                OplogOp::Insert { key, .. }
                | OplogOp::Delete { key, .. }
                | OplogOp::Merge { key, .. } => catalog_keys.iter().any(|k| k == key),
                OplogOp::RemoveRange { start, end, .. } => catalog_keys
                    .iter()
                    .any(|k| start.as_slice() <= k.as_slice() && k.as_slice() < end.as_slice()),
                _ => false,
            };
            if touched {
                return Ok(Some(RebuildRefusal::CatalogChanged { index: entry.index }));
            }
        }
    }
    Ok(None)
}

/// The entries of `history`, all that was written to `namespace` since its
/// creation, from the one that declared the table in force the tree `id` is
/// of. A table dropped before it under the same name wrote rows under the same
/// id: they are not this one's. Refused when the journal does not show that
/// the tree is the table's: the name is not bound now, or not readably, or is
/// bound to another table than `id` names, or the table wrote rows under
/// another id.
///
/// # Errors
///
/// An entry does not decode.
#[cfg(feature = "columnar")]
pub(crate) fn table_history<'j>(
    history: &'j [OplogEntry],
    namespace: NamespaceId,
    id: &str,
) -> StorageResult<Result<&'j [OplogEntry], RebuildRefusal>> {
    use coordinode_core::schema::definition::encode_label_current_revision_key;
    use coordinode_core::schema::label_id::LabelBinding;

    use crate::columnar::{table_of_tree, tree_id};

    let name = table_of_tree(id);
    let pointer = encode_label_current_revision_key(name);
    // The table in force, where its declaration stands in `history`, and the
    // first entry with rows of the name under another id since.
    let mut declared = None;
    let mut elsewhere = None;
    for (at, entry) in history.iter().enumerate() {
        let ops = crate::oplog::convert::resolve_entry_ops(&entry.ops)?;
        let mut current = None;
        for op in ops.iter() {
            if let OplogOp::Namespace { id } = op {
                current = Some(*id);
                continue;
            }
            if current != Some(namespace.as_raw()) {
                continue;
            }
            let schema = op_partition(op) == Some(Partition::Schema);
            let bound = match op {
                OplogOp::ColumnarInsert { table_id, .. } => {
                    if table_id != id && table_of_tree(table_id) == name {
                        elsewhere = elsewhere.or(Some(entry.index));
                    }
                    continue;
                }
                OplogOp::Insert { key, value, .. } if schema && *key == pointer => {
                    LabelBinding::decode(value).and_then(|binding| binding.live_id())
                }
                OplogOp::Delete { key, .. } | OplogOp::Merge { key, .. }
                    if schema && *key == pointer =>
                {
                    None
                }
                OplogOp::RemoveRange { start, end, .. }
                    if schema && *start <= pointer && pointer < *end =>
                {
                    None
                }
                _ => continue,
            };
            declared = match (bound, declared) {
                (Some(label), Some((of, since))) if label == of => Some((of, since)),
                (Some(label), _) => {
                    elsewhere = None;
                    Some((label, at))
                }
                (None, _) => None,
            };
        }
    }
    let Some((label, since)) = declared else {
        return Ok(Err(RebuildRefusal::TableUndeclared));
    };
    if id != name && id != tree_id(name, label, true) {
        return Ok(Err(RebuildRefusal::TableUndeclared));
    }
    if let Some(index) = elsewhere {
        return Ok(Err(RebuildRefusal::CatalogChanged { index }));
    }
    Ok(Ok(&history[since..]))
}

/// Every version, merge operand and deletion `tree` still holds, oldest seqno
/// first; at one seqno, in the order the tree resolves them.
///
/// # Errors
///
/// The tree's index or a data block cannot be read.
pub(crate) fn tree_history(
    tree: &AnyTree,
) -> StorageResult<Box<dyn Iterator<Item = ScanSinceEvent>>> {
    Ok(match tree {
        AnyTree::Standard(t) => Box::new(t.scan_since_seqno(0)?),
        AnyTree::Blob(t) => Box::new(t.scan_since_seqno(0)?),
    })
}

/// [`tree_history`] of the keys from `start` up to `end`, not included, and
/// of every removal of a range of keys that reaches them, whole: tables that
/// hold none of them are not read.
///
/// # Errors
///
/// The tree's index or a data block cannot be read.
pub(crate) fn tree_history_in(
    tree: &AnyTree,
    start: &[u8],
    end: &[u8],
) -> StorageResult<Box<dyn Iterator<Item = ScanSinceEvent>>> {
    let keys = start.to_vec()..end.to_vec();
    Ok(match tree {
        AnyTree::Standard(t) => Box::new(t.scan_since_seqno_in_range(0, keys)?),
        AnyTree::Blob(t) => Box::new(t.scan_since_seqno_in_range(0, keys)?),
    })
}

/// One version of a key, or one merge operand of it, a tree holds: what
/// [`rewrite_tree_values`] hands its caller.
#[derive(Debug, Clone, Copy)]
pub struct StoredVersion<'a> {
    /// The key as stored.
    pub key: &'a [u8],
    /// The value or operand as stored.
    pub value: &'a [u8],
    /// The sequence number the tree holds it at.
    pub seqno: lsm_tree::SeqNo,
    /// Whether it is a merge operand rather than a value.
    pub operand: bool,
}

/// `config` with its trees opened through a view of the files as they
/// stand on the store's own filesystem: what opening a tree writes (its
/// manifest rolled over, its lock) stays in memory, and the directory keeps
/// its files, names and bytes.
pub(crate) fn inspecting(
    config: &crate::engine::config::StorageConfig,
) -> crate::engine::config::StorageConfig {
    let view = match &config.fs {
        Some(fs) => crate::engine::view_fs::ViewFs::over(std::sync::Arc::clone(fs)),
        None => crate::engine::view_fs::ViewFs::new(),
    };
    config.clone().with_fs(std::sync::Arc::new(view))
}

/// The keys the tree of partition `part` at the directory `from` under the
/// endpoints of `config` holds under `prefix`, as it stands: what a caller
/// rewriting the tree reads of it first. Nothing of the tree is changed, on
/// disk or otherwise. The tree is closed to everything else.
///
/// # Errors
///
/// The tree cannot be opened or read.
pub fn tree_keys_under(
    config: &crate::engine::config::StorageConfig,
    part: crate::engine::partition::Partition,
    from: &Path,
    prefix: &[u8],
) -> StorageResult<Vec<Vec<u8>>> {
    use lsm_tree::{AbstractTree as _, Guard as _};
    let tree = inspecting(config)
        .tree_config_at(
            part,
            from,
            lsm_tree::SharedSequenceNumberGenerator::from(
                lsm_tree::SequenceNumberCounter::default(),
            ),
            None,
        )
        .open()?;
    tree.prefix(prefix, lsm_tree::SeqNo::MAX, None)
        .map(|guard| Ok(guard.key()?.to_vec()))
        .collect()
}

/// Hand `visit` every version and merge operand the tree of partition
/// `part` at the directory `from` under the endpoints of `config` holds,
/// each at its own sequence number, oldest first, and change nothing: what
/// a caller reads of a tree before deciding whether it can be rewritten.
/// The directory keeps every file, name and byte it held. The tree is
/// closed to everything else.
///
/// # Errors
///
/// The tree cannot be opened or read, or `visit` refuses a version.
pub fn scan_tree_versions(
    config: &crate::engine::config::StorageConfig,
    part: crate::engine::partition::Partition,
    from: &Path,
    visit: &mut dyn FnMut(StoredVersion<'_>) -> StorageResult<()>,
) -> StorageResult<()> {
    let tree = inspecting(config)
        .tree_config_at(
            part,
            from,
            lsm_tree::SharedSequenceNumberGenerator::from(
                lsm_tree::SequenceNumberCounter::default(),
            ),
            None,
        )
        .open()?;
    for event in tree_history(&tree)? {
        match event {
            ScanSinceEvent::Insert { key, value, seqno } => visit(StoredVersion {
                key: &key,
                value: &value,
                seqno,
                operand: false,
            })?,
            ScanSinceEvent::MergeOperand {
                key,
                operand,
                seqno,
            } => visit(StoredVersion {
                key: &key,
                value: &operand,
                seqno,
                operand: true,
            })?,
            // A version is visited as one stored value; no tree of this
            // engine writes rows as cells.
            ScanSinceEvent::InsertCells { .. } => {
                return Err(StorageError::RowAsCells(
                    "a stored version is read as one value",
                ));
            }
            ScanSinceEvent::PointTombstone { .. }
            | ScanSinceEvent::WeakTombstone { .. }
            | ScanSinceEvent::RangeTombstone { .. } => {}
        }
    }
    Ok(())
}

/// The memtable size past which [`rewrite_tree_values`] writes what it
/// holds to a table, so a large tree is not held in memory whole.
const REWRITE_FLUSH_BYTES: u64 = 64 * 1024 * 1024;

/// Write the tree of partition `part` at the directory `from` under the
/// endpoints of `config` anew at `to`: every version, merge operand and
/// deletion it holds, each at its own sequence number, every value and
/// operand through `rewrite`, and its retention floor. Both trees are closed
/// to everything else; `to` must not hold a tree. The new tree is durable
/// when this returns; putting it in place of the old one is the caller's.
/// Returns the number of values and operands rewritten.
///
/// # Errors
///
/// A tree cannot be opened, read or written, or `rewrite` refuses a value.
pub fn rewrite_tree_values(
    config: &crate::engine::config::StorageConfig,
    part: crate::engine::partition::Partition,
    (from, to): (&Path, &Path),
    routing: Option<&crate::engine::routing::PartitionRouting>,
    rewrite: &mut dyn FnMut(StoredVersion<'_>) -> StorageResult<Vec<u8>>,
) -> StorageResult<u64> {
    use lsm_tree::AbstractTree as _;
    let counter = || {
        lsm_tree::SharedSequenceNumberGenerator::from(lsm_tree::SequenceNumberCounter::default())
    };
    let source = config
        .tree_config_at(part, from, counter(), routing)
        .open()?;
    if let Some(taken) = config
        .endpoints
        .iter()
        .map(|endpoint| endpoint.path.join(to))
        .find(|path| path.exists())
    {
        return Err(StorageError::TargetExists {
            path: taken.display().to_string(),
        });
    }
    // The new tree starts past every seqno the source holds, and its clear
    // refuses every snapshot below that until the history is in and its
    // floor lowered to the source's: no read of it, now or after a crash
    // mid-way, is answered from history the source did not serve.
    let past = source
        .get_highest_seqno()
        .map_or(0, |highest| highest + 1)
        .max(source.retention_floor() + 1);
    let target = config
        .tree_config_at(
            part,
            to,
            lsm_tree::SharedSequenceNumberGenerator::from(lsm_tree::SequenceNumberCounter::new(
                past,
            )),
            routing,
        )
        .open()?;
    target.clear()?;
    let flush = |tree: &AnyTree| -> StorageResult<()> {
        let lock = tree.get_flush_lock();
        tree.rotate_memtable();
        // Nothing below a watermark of zero is collected: every version
        // the source holds is written as it is.
        tree.flush(&lock, 0)?;
        tree.persist_flushes()?;
        Ok(())
    };
    let mut rewritten = 0u64;
    for event in tree_history(&source)? {
        let (_, memtable) = match event {
            ScanSinceEvent::Insert { key, value, seqno } => {
                let value = rewrite(StoredVersion {
                    key: &key,
                    value: &value,
                    seqno,
                    operand: false,
                })?;
                rewritten += 1;
                target.insert(key, value, seqno)
            }
            // `rewrite` takes one value a version; no tree of this engine
            // writes rows as cells.
            ScanSinceEvent::InsertCells { .. } => {
                return Err(StorageError::RowAsCells(
                    "a rewrite takes one value a version",
                ));
            }
            ScanSinceEvent::MergeOperand {
                key,
                operand,
                seqno,
            } => {
                let operand = rewrite(StoredVersion {
                    key: &key,
                    value: &operand,
                    seqno,
                    operand: true,
                })?;
                rewritten += 1;
                target.merge(key, operand, seqno)
            }
            ScanSinceEvent::PointTombstone { key, seqno } => target.remove(key, seqno),
            ScanSinceEvent::WeakTombstone { key, seqno } => target.remove_weak(key, seqno),
            ScanSinceEvent::RangeTombstone {
                start_key,
                end_key,
                seqno,
            } => {
                target.remove_range(start_key, end_key, seqno);
                (0, target.active_memtable().size())
            }
        };
        if memtable > REWRITE_FLUSH_BYTES {
            flush(&target)?;
        }
    }
    flush(&target)?;
    target.sync_devices()?;
    // The clear left the floor at `past`, at or above the source's: lowered
    // to exactly the source's, whichever the source's is.
    target.lower_retention_floor(source.retention_floor())?;
    Ok(rewritten)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

/// Write one event of a tree's history into `tree` at its original seqno.
/// Returns the bytes the write added and the memtable's size after it.
///
/// # Errors
///
/// A row written as cells that `tree` cannot keep, or its write fails.
#[cfg(feature = "columnar")]
pub(crate) fn replay_event(tree: &AnyTree, event: ScanSinceEvent) -> StorageResult<(u64, u64)> {
    Ok(match event {
        ScanSinceEvent::Insert { key, value, seqno } => tree.insert(key, value, seqno),
        ScanSinceEvent::InsertCells { key, cells, seqno } => {
            return insert_cells(tree, key.as_ref(), &cells, seqno);
        }
        ScanSinceEvent::MergeOperand {
            key,
            operand,
            seqno,
        } => tree.merge(key, operand, seqno),
        ScanSinceEvent::PointTombstone { key, seqno } => tree.remove(key, seqno),
        ScanSinceEvent::WeakTombstone { key, seqno } => tree.remove_weak(key, seqno),
        ScanSinceEvent::RangeTombstone {
            start_key,
            end_key,
            seqno,
        } => {
            let added = tree.remove_range(start_key, end_key, seqno);
            (added, tree.active_memtable().size())
        }
    })
}

/// Write a row its source wrote as cells into `tree` at `seqno`, field by
/// field as it was written, so a later operand merges onto it there as it
/// does at the source. Returns the bytes the write added and the memtable's
/// size after it.
///
/// # Errors
///
/// [`StorageError::RowAsCells`] when `tree` keeps no rows as cells (only a
/// tree that separates values does), or the write fails.
pub(crate) fn insert_cells(
    tree: &AnyTree,
    key: &[u8],
    cells: &[lsm_tree::ScanSinceCell],
    seqno: lsm_tree::SeqNo,
) -> StorageResult<(u64, u64)> {
    let AnyTree::Blob(tree) = tree else {
        return Err(StorageError::RowAsCells(
            "the tree written to keeps no rows as cells",
        ));
    };
    let fields: Vec<_> = cells.iter().map(lsm_tree::ScanSinceCell::field).collect();
    Ok(tree.insert_cells(key, &fields, seqno)?)
}
