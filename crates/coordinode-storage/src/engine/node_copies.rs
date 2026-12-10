//! Counting the copies of temporal node states a namespace stored before
//! this process opened it into its [`CopyBook`], by the compaction
//! monitor's pass, for the namespaces whose fills asked for it: never on a
//! read, and no work at all where nobody asked.
//!
//! The copies are found from the timeline revision marks, one seek per
//! temporal node, with no walk of ordinary node records, read straight from
//! the namespace's open trees, so the pass holds nothing that owns the
//! monitor running it. Each copy's weight is its key and stored payload,
//! its tag the revision its header names, read in place. A count resumes
//! where the last portion stopped; one pass counts a bounded number of
//! nodes across every namespace that asked. Until a namespace's count is
//! done no new copy is added to it, so none is written over a zeroed count.

use std::ops::Bound;

use lsm_tree::AbstractTree as _;

use crate::engine::copy_book::{CopyBook, Counting};
use crate::engine::open_sets::{OpenSets, SetTrees};
use crate::engine::partition::Partition;
use crate::error::{StorageError, StorageResult};
use coordinode_core::graph::node::encode_node_key;
use coordinode_core::graph::node_history::{
    NodeCopyHeader, REVISION_PREFIX, decode_revision_key, is_node_copy, revision_prefix,
};

/// Temporal nodes one pass checks for a stored copy, across every
/// namespace that asked.
const COUNT_PORTION: usize = 64;

/// Count the next portion of the stored copies of every namespace whose
/// fills asked, as `seqno` sees the trees. Returns whether any count asked
/// for is left: the monitor then goes on with the next portion.
///
/// The demand is taken at the start, so a namespace asking while the
/// portion runs marks it again and wakes the monitor: no request is lost to
/// a portion that already passed its namespace. A namespace whose count
/// fails is logged and set aside, its flag cleared: the other namespaces
/// are still counted, and its next fill asks again.
pub(crate) fn count_requested(sets: &OpenSets, seqno: lsm_tree::SeqNo) -> bool {
    // Nobody asked: one atomic swap, no list of the namespaces.
    if !sets.take_copy_counts() {
        return false;
    }
    let mut left = COUNT_PORTION;
    let mut more = false;
    for set in sets.namespace_sets() {
        if !set.copy_count_wanted() {
            continue;
        }
        if left == 0 {
            more = true;
            break;
        }
        // Waited for: a fill holds the book only to look at its count and
        // ask for it, never through a fill of its own while the count runs.
        let mut book = set.copy_book().lock();
        match step(&set, &mut book, seqno, left) {
            Ok(looked) => left -= looked,
            Err(e) => {
                tracing::debug!(%e, "the stored copies of a namespace were not counted");
                set.copy_count_served();
                continue;
            }
        }
        if *book.counting() == Counting::Done {
            set.copy_count_served();
        } else {
            more = true;
        }
    }
    #[cfg(test)]
    after_sets();
    if more {
        sets.keep_copy_counts();
    }
    more
}

/// A step a test runs once a portion has passed every namespace and before
/// it settles the demand: the window a request racing the portion's end
/// lands in.
#[cfg(test)]
type AfterSets = Box<dyn FnOnce() + Send>;

#[cfg(test)]
static AFTER_SETS: parking_lot::Mutex<Option<AfterSets>> = parking_lot::Mutex::new(None);

#[cfg(test)]
fn after_sets() {
    let hook = AFTER_SETS.lock().take();
    if let Some(hook) = hook {
        hook();
    }
}

/// Count up to `nodes` temporal nodes of `set` into `book`, resuming where
/// the last portion stopped. Returns how many nodes it looked at.
fn step(
    set: &SetTrees,
    book: &mut CopyBook,
    seqno: lsm_tree::SeqNo,
    nodes: usize,
) -> StorageResult<usize> {
    let Counting::From(resume) = book.counting() else {
        return Ok(0);
    };
    // A namespace with no history tree or no node tree holds no copy.
    let (Some(history), Some(node_tree)) =
        (set.get(Partition::NodeHistory), set.get(Partition::Node))
    else {
        book.set_counting(Counting::Done);
        return Ok(0);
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
    for looked in 0..nodes {
        let first = history
            .range(
                (Bound::Included(start.clone()), Bound::Excluded(end.clone())),
                seqno,
                None,
            )
            .next();
        let Some(row) = first else {
            book.set_counting(Counting::Done);
            return Ok(looked);
        };
        let (key, _) =
            crate::engine::StorageGuard::raw(Partition::NodeHistory, row).into_inner()?;
        let (shard_id, node_id, _) = decode_revision_key(&key).ok_or_else(|| {
            StorageError::Serialization("a key under the revisions names no revision".into())
        })?;
        let node_key = encode_node_key(shard_id, node_id);
        if let Some(value) = node_tree.get(&node_key, seqno)? {
            // Read in place: the stamp after the payload is not the copy's.
            let payload = if crate::engine::revision::stamped(Partition::Node, &node_key) {
                crate::engine::revision::payload_of(&value)?
            } else {
                &value
            };
            if is_node_copy(payload) {
                let (header, _) = NodeCopyHeader::read(payload)
                    .map_err(|e| StorageError::Serialization(e.to_string()))?;
                book.record(
                    &node_key,
                    (node_key.len() + payload.len()) as u64,
                    header.revision,
                );
            }
        }
        // Past every revision of this node: its prefix with the closing `:`
        // raised.
        start = revision_prefix(shard_id, node_id);
        if let Some(last) = start.last_mut() {
            *last += 1;
        }
    }
    book.set_counting(Counting::From(start));
    Ok(nodes)
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;
