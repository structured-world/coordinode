//! How many times one engine went to its trees for node records, and for how
//! many of them. Compiled for tests only.

use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::engine::StorageIter;
use crate::engine::partition::Partition;

/// The reads of node records since the engine opened, by every thread of it.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NodeReads {
    /// Lookups of one key each.
    pub gets: u64,
    /// Lookups of several keys at once.
    pub batches: u64,
    /// The keys those batches asked for.
    pub batched_keys: u64,
    /// Scans opened.
    pub scans: u64,
    /// The records those scans gave.
    pub scanned: u64,
}

impl NodeReads {
    /// The reads made after `earlier` was taken.
    #[must_use]
    pub fn since(self, earlier: Self) -> Self {
        // The counts only grow, so none is below its earlier one.
        Self {
            gets: self.gets - earlier.gets,
            batches: self.batches - earlier.batches,
            batched_keys: self.batched_keys - earlier.batched_keys,
            scans: self.scans - earlier.scans,
            scanned: self.scanned - earlier.scanned,
        }
    }
}

/// Where an engine counts its [`NodeReads`].
#[derive(Default)]
pub(crate) struct NodeReadCounts(Arc<Counts>);

#[derive(Default)]
struct Counts {
    gets: AtomicU64,
    batches: AtomicU64,
    batched_keys: AtomicU64,
    scans: AtomicU64,
    scanned: AtomicU64,
}

impl NodeReadCounts {
    pub(crate) fn so_far(&self) -> NodeReads {
        let of = |count: &AtomicU64| count.load(Ordering::Relaxed);
        NodeReads {
            gets: of(&self.0.gets),
            batches: of(&self.0.batches),
            batched_keys: of(&self.0.batched_keys),
            scans: of(&self.0.scans),
            scanned: of(&self.0.scanned),
        }
    }

    pub(crate) fn got(&self, part: Partition) {
        if part == Partition::Node {
            self.0.gets.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn got_batch(&self, part: Partition, keys: usize) {
        if part == Partition::Node {
            self.0.batches.fetch_add(1, Ordering::Relaxed);
            self.0
                .batched_keys
                .fetch_add(keys as u64, Ordering::Relaxed);
        }
    }

    /// `iter`, counting what it gives.
    pub(crate) fn scanned(&self, part: Partition, iter: StorageIter) -> StorageIter {
        if part != Partition::Node {
            return iter;
        }
        self.0.scans.fetch_add(1, Ordering::Relaxed);
        let counts = Arc::clone(&self.0);
        Box::new(iter.inspect(move |_| {
            counts.scanned.fetch_add(1, Ordering::Relaxed);
        }))
    }
}
