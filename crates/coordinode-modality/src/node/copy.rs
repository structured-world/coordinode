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

use super::timeline::{self, PieceState, TimelineFields};
use crate::error::{StoreError, StoreResult};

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
    if txn
        .staged_stamped(Partition::NodeHistory, &revision_prefix(shard_id, node_id))
        .next()
        .is_some()
    {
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

/// Build the copy of `node_id`'s state valid at `at` from its timeline as
/// it stands now and keep it under the node's key, unless that key holds an
/// ordinary record. Returns whether a copy was kept: none is for an instant
/// with no positive state. A correction committed while the copy was built
/// leaves it stale, never wrong.
///
/// # Errors
///
/// A storage failure or a version that does not decode.
pub fn fill(
    engine: &StorageEngine,
    shard_id: u16,
    node_id: NodeId,
    at: i64,
    fields: TimelineFields,
) -> StoreResult<bool> {
    let key = encode_node_key(shard_id, node_id);
    if let Some(current) = engine.get(Partition::Node, &key)?
        && !is_node_copy(&current)
    {
        return Ok(false);
    }
    let view = engine.snapshot();
    // The revision first, then the timeline at the same view: the copy
    // states the revision it was built from.
    let Some(revision) = latest_revision(engine, Some(view), shard_id, node_id)? else {
        return Ok(false);
    };
    let versions = timeline::versions_at(engine, view, shard_id, node_id)?;
    let pieces = timeline::pieces_of(versions, fields);
    let Some(piece) = pieces
        .into_iter()
        .find(|p| p.from.is_none_or(|f| f <= at) && p.until.is_none_or(|u| at < u))
    else {
        return Ok(false);
    };
    let (PieceState::Positive(record), Some(base)) = (piece.state, piece.base) else {
        return Ok(false);
    };
    let record = record
        .to_msgpack()
        .map_err(|e| undecodable(&e.to_string()))?;
    let copy = NodeCopy {
        from: piece.from,
        until: piece.until,
        base,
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
