//! The working set of a namespace's derived copies: optional records a
//! reader keeps beside authoritative data to answer the next read faster,
//! which nothing depends on and any of which may be dropped at any time.
//!
//! The book holds which keys carry a copy, the bytes each takes and the
//! order they were filled in, so the set stays within a byte budget: a fill
//! that would pass it first drops the oldest copies, by their keys. Reads
//! that hit a copy do not touch the book. It lives with the namespace's open
//! trees and is process-local: after an open the copies already stored are
//! counted in again before the first fill, never written over a zeroed
//! count. What it says is a hint about the store, so the owner of the copies
//! checks a key still holds the copy it recorded before dropping it.

use std::collections::VecDeque;

/// One copy as the book recorded it: its key, the bytes it takes, the tag
/// its owner checks before dropping it, and when it was filled.
struct Entry {
    weight: u64,
    tag: u64,
    filled: u64,
}

/// The copies of one namespace, by key, with their fill order.
#[derive(Default)]
pub struct CopyBook {
    /// Whether the copies stored before this process opened the namespace
    /// were counted in.
    counted: bool,
    /// Every recorded copy, by key.
    held: rustc_hash::FxHashMap<Vec<u8>, Entry>,
    /// Keys in fill order, each with the fill it was recorded at: an entry
    /// whose fill no longer matches the key's record was dropped or filled
    /// again, and is passed over.
    order: VecDeque<(Vec<u8>, u64)>,
    /// The bytes of every recorded copy.
    bytes: u64,
    /// The next fill's number.
    next: u64,
}

impl CopyBook {
    /// Whether the copies already stored were counted in since the open.
    #[must_use]
    pub fn counted(&self) -> bool {
        self.counted
    }

    /// Mark the copies already stored as counted in.
    pub fn mark_counted(&mut self) {
        self.counted = true;
    }

    /// The bytes the recorded copies take.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The bytes the copy recorded at `key` takes; zero when none is.
    #[must_use]
    pub fn weight_of(&self, key: &[u8]) -> u64 {
        self.held.get(key).map_or(0, |e| e.weight)
    }

    /// Record the copy at `key`, of `weight` bytes, with its owner's `tag`,
    /// as the newest fill; a copy recorded before at the key is replaced.
    pub fn record(&mut self, key: &[u8], weight: u64, tag: u64) {
        self.forget(key);
        let filled = self.next;
        self.next += 1;
        self.held.insert(
            key.to_vec(),
            Entry {
                weight,
                tag,
                filled,
            },
        );
        self.order.push_back((key.to_vec(), filled));
        self.bytes += weight;
    }

    /// Forget the copy at `key`, if one is recorded: it was dropped.
    pub fn forget(&mut self, key: &[u8]) {
        if let Some(entry) = self.held.remove(key) {
            self.bytes -= entry.weight;
        }
    }

    /// The oldest recorded copy, taken out of the book: its key and its
    /// owner's tag. `None` when none is recorded.
    pub fn take_oldest(&mut self) -> Option<(Vec<u8>, u64)> {
        while let Some((key, filled)) = self.order.pop_front() {
            if self.held.get(&key).is_some_and(|e| e.filled == filled) {
                let entry = self.held.remove(&key)?;
                self.bytes -= entry.weight;
                return Some((key, entry.tag));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests;
