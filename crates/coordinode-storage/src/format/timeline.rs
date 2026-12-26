//! Whether a store holds rows of the temporal layout releases before 0.14
//! wrote: versions of temporal nodes beside nodes' own records and history
//! assertions as full records. This release keeps versions in their
//! timeline and assertions in a directory of blocks, and reads nothing
//! else. A store's format number and its revisions line are the same in
//! both layouts, so what the format marker cannot tell is found by reading
//! the store once; the marker then records it ([`super::TIMELINE_LINE`]).
//!
//! The search reads and never writes: the trees are opened through a view
//! of the store's own filesystem that keeps whatever an open would write in
//! memory, and the log is read from its segment files. It reads what an open
//! of the store would read and serve: the node and history trees of every
//! namespace the open would open, as their latest visible state (a version
//! a tombstone hides is not live and not judged), and every entry the
//! retained log still holds, covered or not. A covered entry is not applied
//! again, but the log hands it to its readers (a change stream from the
//! start of the log, a member catching up), so a store whose log still
//! holds a row of the earlier layout is refused like one whose trees do.

use std::path::{Path, PathBuf};

use coordinode_core::graph::node::{NODE_HISTORY_PREFIX, NODE_KEY_PREFIX};
use coordinode_core::graph::node_history::{
    PreTimelineRow, pre_timeline_history_row, pre_timeline_node_row,
};
use coordinode_core::txn::proposal::Mutation;

use crate::engine::config::StorageConfig;
use crate::engine::partition::Partition;
use crate::engine::scope::{NamespaceId, TreeId};
use crate::error::{StorageError, StorageResult};
use crate::oplog::entry::OplogOp;

/// A row of the earlier layout and where it was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreTimelineFinding {
    /// What the row is.
    pub row: PreTimelineRow,
    /// Where it lies: a tree of a namespace, an entry of a log.
    pub place: String,
}

impl PreTimelineFinding {
    /// The refusal of the store at `path` for this row.
    #[must_use]
    pub fn refusal(self, path: &Path) -> StorageError {
        StorageError::PreTimelineLayout {
            path: path.display().to_string(),
            place: self.place,
            row: self.row,
        }
    }
}

/// The first row of the earlier temporal layout in the store `config`
/// names, or `None` when it holds none: every tree the store's open would
/// open and every entry its retained log holds have been read. Nothing of
/// the store is changed.
///
/// # Errors
///
/// A tree or a log segment cannot be opened or read, or the store's
/// routing names an endpoint `config` lacks.
pub fn find_pre_timeline_row(config: &StorageConfig) -> StorageResult<Option<PreTimelineFinding>> {
    if let Some(found) = find_in_trees(config)? {
        return Ok(Some(found));
    }
    find_in_logs(config)
}

/// [`find_pre_timeline_row`] over the trees.
fn find_in_trees(config: &StorageConfig) -> StorageResult<Option<PreTimelineFinding>> {
    use lsm_tree::{AbstractTree as _, Guard as _};
    let view = crate::engine::rebuild::inspecting(config);
    let records = deployment_records(&view)?;
    let node_routing = routing(&records, config, Partition::Node)?;
    let history_routing = routing(&records, config, Partition::NodeHistory)?;
    for namespace in namespaces(config, &records)? {
        let node = view
            .tree_config_at(
                Partition::Node,
                &TreeId::namespace(namespace, Partition::Node).dir(),
                fresh_seqno(),
                Some(&node_routing),
            )
            .open()?;
        for guard in node.prefix(NODE_KEY_PREFIX, lsm_tree::SeqNo::MAX, None) {
            if let Some(row) = pre_timeline_node_row(&guard.key()?) {
                return Ok(Some(PreTimelineFinding {
                    row,
                    place: format!("the node tree of namespace {namespace}"),
                }));
            }
        }
        let history = view
            .tree_config_at(
                Partition::NodeHistory,
                &TreeId::namespace(namespace, Partition::NodeHistory).dir(),
                fresh_seqno(),
                Some(&history_routing),
            )
            .open()?;
        for guard in history.prefix(NODE_HISTORY_PREFIX, lsm_tree::SeqNo::MAX, None) {
            let (key, value) = guard.into_inner()?;
            // A stored value carries its revision after the payload the
            // write handed over; the layout is judged on the payload.
            let payload = if crate::engine::revision::stamped(Partition::NodeHistory, &key) {
                crate::engine::revision::payload_of(&value)?
            } else {
                &value
            };
            if let Some(row) = pre_timeline_history_row(&key, payload) {
                return Ok(Some(PreTimelineFinding {
                    row,
                    place: format!("the node history tree of namespace {namespace}"),
                }));
            }
        }
    }
    Ok(None)
}

/// A sequence of its own for a tree opened only to be read.
pub(super) fn fresh_seqno() -> lsm_tree::SharedSequenceNumberGenerator {
    lsm_tree::SharedSequenceNumberGenerator::from(lsm_tree::SequenceNumberCounter::default())
}

/// The tree of the deployment's own records, opened through `view`
/// ([`crate::engine::rebuild::inspecting`]).
pub(super) fn deployment_records(view: &StorageConfig) -> StorageResult<lsm_tree::AnyTree> {
    Ok(view
        .tree_config_at(
            Partition::Deployment,
            &TreeId::system(Partition::Deployment).dir(),
            fresh_seqno(),
            None,
        )
        .open()?)
}

/// Where the tables of `part` lie, as the store recorded it; the default
/// for `config`'s endpoints when it recorded none, as its open would take.
pub(super) fn routing(
    records: &lsm_tree::AnyTree,
    config: &StorageConfig,
    part: Partition,
) -> StorageResult<crate::engine::routing::PartitionRouting> {
    Ok(crate::engine::core::persisted_partition_routing(
        records,
        lsm_tree::SeqNo::MAX,
        &config.endpoints,
        part,
        config.relocated,
    )?
    .unwrap_or_else(|| {
        crate::engine::routing::PartitionRouting::default_for_endpoints(&config.endpoints)
    }))
}

/// The namespaces the store's open would open: every one whose directory
/// lies under an endpoint and every one the catalog holds live, less those
/// the catalog holds dropping, whose trees the open removes unread.
pub(super) fn namespaces(
    config: &StorageConfig,
    records: &lsm_tree::AnyTree,
) -> StorageResult<std::collections::BTreeSet<NamespaceId>> {
    use crate::engine::core::namespace_open::{catalog_at, namespaces_on_disk};
    let (mut open, complete) = namespaces_on_disk(&config.endpoints);
    // A namespace missing from a partial listing may hold trees: the store
    // is not read whole, so nothing is recorded of it.
    if !complete {
        return Err(StorageError::Io(format!(
            "the namespace directories under {} could not all be listed",
            config.data_dir().display()
        )));
    }
    for (id, record) in catalog_at(records, lsm_tree::SeqNo::MAX)? {
        if record.state == coordinode_core::namespace::NamespaceState::Live {
            open.insert(id);
        } else {
            open.remove(&id);
        }
    }
    Ok(open)
}

/// [`find_pre_timeline_row`] over the retained logs: each shard's log, its
/// segments on every endpoint together, as its open reads it once
/// recovered. What recovery would cut off or set aside is not part of it.
fn find_in_logs(config: &StorageConfig) -> StorageResult<Option<PreTimelineFinding>> {
    for (shard, dirs) in shard_logs(config)? {
        let mut found = None;
        crate::oplog::manager::visit_retained_entries(&dirs, shard, |entry| {
            found = entry_row(&entry.ops)?.map(|row| (entry.index, row));
            Ok(found.is_none())
        })?;
        if let Some((index, row)) = found {
            return Ok(Some(PreTimelineFinding {
                row,
                place: format!("entry {index} of log shard {shard}"),
            }));
        }
    }
    Ok(None)
}

/// Each shard's log directories under the durable endpoints of `config`.
///
/// # Errors
///
/// A log directory or one of its entries cannot be read: a store not read
/// whole is never taken for one read.
pub(super) fn shard_logs(
    config: &StorageConfig,
) -> StorageResult<std::collections::BTreeMap<crate::oplog::entry::ShardId, Vec<PathBuf>>> {
    let mut shards: std::collections::BTreeMap<_, Vec<PathBuf>> = std::collections::BTreeMap::new();
    for endpoint in &config.endpoints {
        if endpoint.durability == crate::engine::config::Durability::Volatile {
            continue;
        }
        let root = endpoint.path.join("oplog");
        let entries = match std::fs::read_dir(&root) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(StorageError::Io(format!("list {}: {e}", root.display()))),
        };
        for entry in entries {
            let entry =
                entry.map_err(|e| StorageError::Io(format!("list {}: {e}", root.display())))?;
            let Some(shard) = entry
                .file_name()
                .to_str()
                .and_then(|name| name.parse::<crate::oplog::entry::ShardId>().ok())
            else {
                continue;
            };
            shards.entry(shard).or_default().push(entry.path());
        }
    }
    Ok(shards)
}

/// The first row of the earlier layout one log entry's `ops` write: its
/// direct writes and the rows of every unit frame, in a journal's entry and
/// a consensus log's alike (a consensus entry's proposals follow its
/// wrapper as units). A unit is judged by every row its frame holds,
/// whether or not its apply took it: the log hands the frame to its readers
/// either way.
fn entry_row(ops: &[OplogOp]) -> StorageResult<Option<PreTimelineRow>> {
    for op in ops {
        let found = match op {
            OplogOp::Insert {
                partition,
                key,
                value,
            } => written_row(
                crate::placement::partition_from_wire_tag(*partition),
                key,
                value,
            ),
            OplogOp::Merge {
                partition,
                key,
                operand,
            } => written_row(
                crate::placement::partition_from_wire_tag(*partition),
                key,
                operand,
            ),
            // A unit is judged frame by frame, the rows only: whether its
            // apply took it is a decision for the stream, not the layout.
            // A frame that does not decode is an error, never passed over.
            OplogOp::Unit { frame } => coordinode_core::txn::frame::decode_proposal_rows(
                frame,
                &coordinode_core::txn::frame::DecodeLimits::DEFAULT,
            )?
            .0
            .mutations
            .iter()
            .find_map(mutation_row),
            _ => None,
        };
        if found.is_some() {
            return Ok(found);
        }
    }
    Ok(None)
}

/// The row of the earlier layout `mutation` writes, if it writes one: the
/// same judgement for every reader of logical writes (a log entry, the
/// records of an image).
#[must_use]
pub fn mutation_row(mutation: &Mutation) -> Option<PreTimelineRow> {
    match mutation {
        Mutation::Put {
            partition,
            key,
            value,
        } => written_row(Some(Partition::from(*partition)), key, value),
        Mutation::Merge {
            partition,
            key,
            operand,
        } => written_row(Some(Partition::from(*partition)), key, operand),
        _ => None,
    }
}

/// The row of the earlier layout a record of `payload` at `key` of `part`
/// is, if it is one: what an image or a stream of records is judged by
/// before anything installs it. `payload` is the record's value without the
/// revision a stored record carries.
#[must_use]
pub fn record_row(part: Partition, key: &[u8], payload: &[u8]) -> Option<PreTimelineRow> {
    written_row(Some(part), key, payload)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

/// The row of the earlier layout a write of `payload` at `key` of `part`
/// puts in place. Removals never do: they leave no row.
fn written_row(part: Option<Partition>, key: &[u8], payload: &[u8]) -> Option<PreTimelineRow> {
    match part? {
        Partition::Node => pre_timeline_node_row(key),
        Partition::NodeHistory => pre_timeline_history_row(key, payload),
        _ => None,
    }
}
