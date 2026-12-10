//! Verified full copies of temporal node states, kept under the node's own
//! key in the node partition in front of the canonical timeline.
//!
//! A copy is a representation, never authority. A read serves from it only
//! with the evidence the copy carries: the valid time it covers, and that no
//! revision of the node's timeline is newer than the one it was built from,
//! as the reader's snapshot sees the revisions. Every canonical commit of a
//! temporal node writes a revision mark replicated with it, so a correction
//! makes older copies stale on every member at once, and a late fill that a
//! correction overtook is stale from the start. Filling and evicting write
//! the local store only: no consensus, no logical version, no event.

use coordinode_core::graph::node::{NodeId, NodeRecord, encode_node_key};
use coordinode_core::graph::node_history::{
    NodeCopy, decode_revision_key, is_node_copy, revision_prefix,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::transaction::Transaction;

use crate::error::{StoreError, StoreResult};

/// The valid time a copy covers and the version its state is read from: the
/// interval over which that one version holds the state, cut at its own
/// bounds and at the next version's start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Coverage {
    /// Where the version's state starts; `None` from the beginning of time.
    pub from: Option<i64>,
    /// Where it ends, exclusive; `None` for good.
    pub until: Option<i64>,
    /// The valid start of the version.
    pub base: i64,
}

fn undecodable(message: &str) -> StoreError {
    StoreError::Decode {
        kind: "node copy",
        message: message.to_owned(),
    }
}

/// The newest timeline revision of `node_id` at `view` (the latest state
/// when `None`); `None` for a node with no timeline.
fn latest_revision(
    engine: &StorageEngine,
    view: Option<lsm_tree::SeqNo>,
    shard_id: u16,
    node_id: NodeId,
) -> StoreResult<Option<u64>> {
    let prefix = revision_prefix(shard_id, node_id);
    let mut rows = match view {
        Some(view) => engine.snapshot_prefix_iter(&view, Partition::NodeHistory, &prefix)?,
        None => engine.prefix_scan(Partition::NodeHistory, &prefix)?,
    };
    // Revisions sort by commit: the newest is the last.
    let Some(row) = rows.next_back() else {
        return Ok(None);
    };
    let (key, _) = row
        .into_inner()
        .map_err(coordinode_storage::error::StorageError::from)?;
    decode_revision_key(&key)
        .map(|(_, _, commit)| Some(commit))
        .ok_or_else(|| undecodable("a key under a node's revisions names no revision"))
}

/// What a copy read found.
#[derive(Debug)]
pub enum CopyRead {
    /// The copy serves: the state valid at the instant, with the start of
    /// the version it is read from.
    Hit {
        /// The version's valid start.
        base: i64,
        /// The state.
        record: NodeRecord,
    },
    /// No copy serves: none is there, it covers another instant, or its
    /// evidence does not hold for this reader. The canonical timeline
    /// answers.
    Miss,
    /// A copy is there whose revision is older than the newest one: it can
    /// serve no reader from now on.
    Stale,
}

/// The state of temporal node `node_id` valid at `at` from its copy, as
/// `txn` would read it from the timeline, or why the copy does not serve.
/// A transaction that wrote the node's timeline itself reads the timeline.
///
/// # Errors
///
/// A storage failure, or a copy that does not decode.
pub fn read(txn: &Transaction, shard_id: u16, node_id: NodeId, at: i64) -> StoreResult<CopyRead> {
    if writes_timeline(txn, shard_id, node_id) {
        return Ok(CopyRead::Miss);
    }
    let Some(bytes) = txn.read_untracked(Partition::Node, &encode_node_key(shard_id, node_id))?
    else {
        return Ok(CopyRead::Miss);
    };
    if !is_node_copy(&bytes) {
        return Ok(CopyRead::Miss);
    }
    let copy = NodeCopy::decode(&bytes).map_err(|e| undecodable(&e.to_string()))?;
    let view = txn.snapshot();
    // The reader's snapshot holds the revision the copy was built from, and
    // nothing newer: then the copy holds what the timeline holds for it.
    if view.is_some_and(|view| copy.revision >= view) {
        return Ok(CopyRead::Miss);
    }
    match latest_revision(txn.engine(), view, shard_id, node_id)? {
        Some(newest) if newest == copy.revision => {}
        Some(newest) if newest > copy.revision => return Ok(CopyRead::Stale),
        // Older than the copy's, or none: the reader sees a timeline the
        // copy was not built from.
        _ => return Ok(CopyRead::Miss),
    }
    if !copy.covers(at) {
        return Ok(CopyRead::Miss);
    }
    let record = NodeRecord::from_msgpack(&copy.record).map_err(|e| undecodable(&e.to_string()))?;
    Ok(CopyRead::Hit {
        base: copy.base,
        record,
    })
}

/// Whether `txn` itself staged a change of `node_id`'s timeline: then what it
/// reads of the node is its own, not yet committed, and no copy shared with
/// other readers is read or built from it.
pub fn writes_timeline(txn: &Transaction, shard_id: u16, node_id: NodeId) -> bool {
    txn.staged_stamped(Partition::NodeHistory, &revision_prefix(shard_id, node_id))
        .next()
        .is_some()
}

/// Keep under `node_id`'s key a copy of `record`, the state `txn` resolved
/// from the node's timeline over `coverage`, stating the newest revision of
/// the timeline `txn`'s snapshot holds. Nothing is kept when `txn` has no
/// snapshot (the state and the revision would then come from two separate
/// reads of the latest data, which a commit between them could make
/// disagree), when `txn` wrote the node's timeline itself, when the snapshot
/// holds no revision, when the key holds an ordinary record, or when it holds
/// a copy of a newer revision. Returns whether a copy was kept. A correction
/// committed after the snapshot leaves the copy stale, never wrong; two fills
/// racing may leave either copy, and a copy whose revision is not the newest
/// serves no reader.
///
/// # Errors
///
/// A storage failure, or a record that does not encode.
pub fn fill(
    txn: &Transaction,
    shard_id: u16,
    node_id: NodeId,
    coverage: Coverage,
    record: &NodeRecord,
) -> StoreResult<bool> {
    let Some(view) = txn.snapshot() else {
        return Ok(false);
    };
    if writes_timeline(txn, shard_id, node_id) {
        return Ok(false);
    }
    let engine = txn.engine();
    let Some(revision) = latest_revision(engine, Some(view), shard_id, node_id)? else {
        return Ok(false);
    };
    let key = encode_node_key(shard_id, node_id);
    if let Some(current) = engine.get(Partition::Node, &key)? {
        if !is_node_copy(&current) {
            return Ok(false);
        }
        // A copy of a newer revision serves more readers than this one would.
        if NodeCopy::decode(&current).is_ok_and(|held| held.revision > revision) {
            return Ok(false);
        }
    }
    let record = record
        .to_msgpack()
        .map_err(|e| undecodable(&e.to_string()))?;
    let copy = NodeCopy {
        from: coverage.from,
        until: coverage.until,
        base: coverage.base,
        revision,
        record,
    };
    engine.put(Partition::Node, &key, &copy.encode())?;
    Ok(true)
}

/// Drop `node_id`'s copy, if its key holds one: the timeline keeps every
/// state, so nothing logical is lost.
///
/// # Errors
///
/// A storage failure.
pub fn evict(engine: &StorageEngine, shard_id: u16, node_id: NodeId) -> StoreResult<bool> {
    let key = encode_node_key(shard_id, node_id);
    match engine.get(Partition::Node, &key)? {
        Some(current) if is_node_copy(&current) => {
            engine.delete(Partition::Node, &key)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}
