//! Counting the copies of temporal node states a namespace stored before
//! this process opened it into its [`CopyBook`], a bounded portion at a
//! time, by the compaction monitor's pass: never on a read.
//!
//! The copies are found from the timeline revision marks, one seek per
//! temporal node, with no walk of ordinary node records; each copy's weight
//! is its key and stored bytes, its tag the revision its header names. A
//! count resumes where the last portion stopped. Until it is done no new
//! copy is added, so none is written over a zeroed count.

use crate::engine::copy_book::{CopyBook, Counting};
use crate::engine::core::StorageEngine;
use crate::engine::partition::Partition;
use crate::error::{StorageError, StorageResult};
use coordinode_core::graph::node::encode_node_key;
use coordinode_core::graph::node_history::{
    NodeCopyHeader, REVISION_PREFIX, decode_revision_key, is_node_copy, revision_prefix,
};

/// Temporal nodes one portion checks for a stored copy.
const COUNT_PORTION: usize = 64;

/// Count the next portion of `engine`'s namespace's stored copies into its
/// book, unless the count is done or another caller holds the book. Returns
/// whether more is left to count.
///
/// # Errors
///
/// A storage failure, or a stored copy whose header does not decode.
pub(crate) fn count_portion(engine: &StorageEngine) -> StorageResult<bool> {
    let Some(mut book) = engine.try_copy_book()? else {
        return Ok(true);
    };
    step(engine, &mut book)?;
    Ok(*book.counting() != Counting::Done)
}

fn step(engine: &StorageEngine, book: &mut CopyBook) -> StorageResult<()> {
    let Counting::From(resume) = book.counting() else {
        return Ok(());
    };
    let mut start = if resume.is_empty() {
        REVISION_PREFIX.to_vec()
    } else {
        resume.clone()
    };
    let mut end = REVISION_PREFIX.to_vec();
    if let Some(last) = end.last_mut() {
        *last += 1;
    }
    let view = engine.snapshot();
    for _ in 0..COUNT_PORTION {
        let Some(row) = engine
            .snapshot_range_iter(&view, Partition::NodeHistory, &start, &end)?
            .next()
        else {
            book.set_counting(Counting::Done);
            return Ok(());
        };
        let (key, _) = row.into_inner()?;
        let (shard_id, node_id, _) = decode_revision_key(&key).ok_or_else(|| {
            StorageError::Serialization("a key under the revisions names no revision".into())
        })?;
        let node_key = encode_node_key(shard_id, node_id);
        if let Some(bytes) = engine.get(Partition::Node, &node_key)?
            && is_node_copy(&bytes)
        {
            let (header, _) = NodeCopyHeader::read(&bytes)
                .map_err(|e| StorageError::Serialization(e.to_string()))?;
            book.record(
                &node_key,
                (node_key.len() + bytes.len()) as u64,
                header.revision,
            );
        }
        // Past every revision of this node: its prefix with the closing `:`
        // raised.
        start = revision_prefix(shard_id, node_id);
        if let Some(last) = start.last_mut() {
            *last += 1;
        }
    }
    book.set_counting(Counting::From(start));
    Ok(())
}
