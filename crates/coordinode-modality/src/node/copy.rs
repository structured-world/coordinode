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

use coordinode_core::budget::MemoryCharge;
use coordinode_core::graph::node::{NodeId, NodeRecord, encode_node_key};
use coordinode_core::graph::node_history::{
    NodeCopyHeader, decode_revision_key, is_node_copy, revision_prefix,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::transaction::Transaction;

use super::LocalNodeStore;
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
/// The copy is judged and decoded where the store holds it. `charge` pays for
/// what the state holds past its own struct before it is decoded, and for
/// nothing when no copy serves.
///
/// # Errors
///
/// A storage failure, the budget's refusal, or a copy that does not decode.
pub fn read(
    txn: &Transaction,
    shard_id: u16,
    node_id: NodeId,
    at: i64,
    charge: &mut MemoryCharge<'_>,
) -> StoreResult<CopyRead> {
    if writes_timeline(txn, shard_id, node_id) {
        return Ok(CopyRead::Miss);
    }
    let key = encode_node_key(shard_id, node_id);
    txn.read_with(Partition::Node, &key, |stored| match stored {
        Some(bytes) if is_node_copy(bytes) => served(txn, (shard_id, node_id), at, bytes, charge),
        _ => Ok(CopyRead::Miss),
    })?
}

/// What the copy `bytes` of the node serves a read at `at`.
fn served(
    txn: &Transaction,
    (shard_id, node_id): (u16, NodeId),
    at: i64,
    bytes: &[u8],
    charge: &mut MemoryCharge<'_>,
) -> StoreResult<CopyRead> {
    let (copy, state) = NodeCopyHeader::read(bytes).map_err(|e| undecodable(&e.to_string()))?;
    // The copy serves only when the newest revision the reader's snapshot
    // holds is the one it was built from: then the copy holds what the
    // timeline holds for this reader. Revisions are commit timestamps, so
    // they are compared with the revisions the snapshot holds, never with
    // the snapshot's storage sequence number.
    match latest_revision(txn.engine(), txn.snapshot(), shard_id, node_id)? {
        Some(newest) if newest == copy.revision => {}
        Some(newest) if newest > copy.revision => return Ok(CopyRead::Stale),
        // Older than the copy's, or none: the reader sees a timeline the
        // copy was not built from.
        _ => return Ok(CopyRead::Miss),
    }
    if !copy.covers(at) {
        return Ok(CopyRead::Miss);
    }
    Ok(CopyRead::Hit {
        base: copy.base,
        record: LocalNodeStore::decode_record_charged(state, charge)?,
    })
}

/// The bytes the copies of one namespace may take together, counted by the
/// encoded size of each copy and its key. A copy only spares a read of the
/// node's history, so what bounds it is the disk and compaction work stored
/// copies cost, not memory: the working set of recently read temporal states
/// fits, and a read past it is answered from the history as it would be with
/// no copy at all. Not an operator setting: the store's own footprint limits
/// stay the physical bound, and a copy that does not fit them is not written.
pub const COPY_BUDGET: u64 = 64 << 20;

/// Copies one fill drops at most to make room: a fill that would need more
/// is skipped, the room made so far kept for the next one.
const DROPS_PER_FILL: usize = 8;

/// Drop the copy at `key` if it is still the one recorded with `revision`,
/// without waiting for the store to reclaim room for the tombstone. Returns
/// whether the recorded copy is gone (dropped now, or no longer there: a
/// newer copy of the key, or a record that is no copy, stays); `false` when
/// the drop could not be written now, the copy still there.
fn drop_recorded(engine: &StorageEngine, key: &[u8], revision: u64) -> StoreResult<bool> {
    match engine.get(Partition::Node, key)? {
        Some(bytes)
            if is_node_copy(&bytes)
                && NodeCopyHeader::read(&bytes).is_ok_and(|(h, _)| h.revision == revision) =>
        {
            Ok(engine.delete_optional(Partition::Node, key)?)
        }
        _ => Ok(true),
    }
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
/// a copy of a newer revision. A stale copy at the key is replaced.
///
/// The namespace's copies stay within `budget` bytes: the oldest filled are
/// dropped first, by key, to make room, at most a few per fill. Every step
/// is optional and never waits: a fill is skipped while another caller
/// changes the working set, while the storage maintenance has not finished
/// counting the copies stored before the open (it is woken to go on), when
/// the copy would pass the budget (its encoding stops there, the buffer it
/// grows reserved from `memory` first), when room would take more drops
/// than one fill makes or a drop cannot be written now, and when the store's
/// footprint has no room for the copy. The read the fill follows is answered
/// all the same. Returns whether a copy was kept. A correction committed
/// after the snapshot leaves the copy stale, never wrong; two fills racing
/// may leave either copy, and a copy whose revision is not the newest serves
/// no reader.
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
    budget: u64,
    memory: &coordinode_core::budget::QueryBudget,
) -> StoreResult<bool> {
    let Some(view) = txn.snapshot() else {
        return Ok(false);
    };
    if writes_timeline(txn, shard_id, node_id) {
        return Ok(false);
    }
    let engine = txn.engine();
    let Some(mut book) = engine.try_copy_book()? else {
        return Ok(false);
    };
    if *book.counting() != coordinode_storage::engine::copy_book::Counting::Done {
        engine.request_copy_count()?;
        return Ok(false);
    }
    let Some(revision) = latest_revision(engine, Some(view), shard_id, node_id)? else {
        return Ok(false);
    };
    let key = encode_node_key(shard_id, node_id);
    if let Some(current) = engine.get(Partition::Node, &key)? {
        if !is_node_copy(&current) {
            return Ok(false);
        }
        // A copy of a newer revision serves more readers than this one would.
        if NodeCopyHeader::read(&current).is_ok_and(|(held, _)| held.revision > revision) {
            return Ok(false);
        }
    }
    // Encoded once, into the one buffer it is written from, stopping where
    // the budget would be passed; what the buffer grows to is reserved from
    // the reader's memory first.
    let mut scratch = memory.empty_charge();
    let Some(limit) = usize::try_from(budget)
        .ok()
        .and_then(|b| b.checked_sub(key.len()))
    else {
        return Ok(false);
    };
    let Some(encoded) = (NodeCopyHeader {
        from: coverage.from,
        until: coverage.until,
        base: coverage.base,
        revision,
    })
    .encode_bounded(record, limit, &mut |bytes| scratch.grow(bytes).is_ok())
    .map_err(|e| undecodable(&e.to_string()))?
    else {
        return Ok(false);
    };
    let weight = (key.len() + encoded.len()) as u64;
    // The key's own copy is replaced, so its bytes count as freed.
    let mut drops = 0;
    while book.bytes() - book.weight_of(&key) + weight > budget {
        let Some((oldest, tag)) = book.oldest().map(|(k, t)| (k.to_vec(), t)) else {
            break;
        };
        if drops == DROPS_PER_FILL || !drop_recorded(engine, &oldest, tag)? {
            return Ok(false);
        }
        book.forget(&oldest);
        drops += 1;
    }
    if !engine.put_optional(Partition::Node, &key, &encoded)? {
        return Ok(false);
    }
    book.record(&key, weight, revision);
    Ok(true)
}
