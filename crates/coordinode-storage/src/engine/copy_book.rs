//! The working set of a namespace's derived copies: optional records a
//! reader keeps beside authoritative data to answer the next read faster,
//! which nothing depends on and any of which may be dropped at any time.
//!
//! The book holds which keys carry a copy, the bytes each takes and the
//! order they were filled in, so the set stays within a byte budget: a fill
//! that would pass it first drops the oldest copies, by their keys. Reads
//! that hit a copy do not touch the book. It lives with the namespace's open
//! trees and is process-local: after an open the copies already stored are
//! counted in, a bounded portion at a time, before any new copy is added,
//! never written over a zeroed count. What it says is a hint about the
//! store, so the owner of the copies checks a key still holds the copy it
//! recorded before dropping it, and a copy leaves the book only once it is
//! gone from the store.

use std::collections::BTreeMap;

/// One copy as the book recorded it: the bytes it takes, the tag its owner
/// checks before dropping it, and when it was filled.
struct Entry {
    weight: u64,
    tag: u64,
    filled: u64,
}

/// How far the count of the copies stored before the open has come.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Counting {
    /// Not finished: the next portion resumes at this key.
    From(Vec<u8>),
    /// Every stored copy is counted in.
    Done,
}

/// The copies of one namespace, by key, with their fill order.
pub struct CopyBook {
    counting: Counting,
    /// Every recorded copy, by key.
    held: rustc_hash::FxHashMap<Vec<u8>, Entry>,
    /// The key of every recorded copy by the fill it was recorded at: one
    /// place per key, so the order is as large as the set, however often a
    /// key is filled again.
    order: BTreeMap<u64, Vec<u8>>,
    /// The bytes of every recorded copy.
    bytes: u64,
    /// The next fill's number.
    next: u64,
}

impl Default for CopyBook {
    fn default() -> Self {
        Self {
            counting: Counting::From(Vec::new()),
            held: rustc_hash::FxHashMap::default(),
            order: BTreeMap::new(),
            bytes: 0,
            next: 0,
        }
    }
}

impl CopyBook {
    /// How far the count of the copies stored before the open has come.
    #[must_use]
    pub fn counting(&self) -> &Counting {
        &self.counting
    }

    /// Note how far the count has come.
    pub fn set_counting(&mut self, counting: Counting) {
        self.counting = counting;
    }

    /// The bytes the recorded copies take.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// How many copies are recorded.
    #[must_use]
    pub fn len(&self) -> usize {
        self.held.len()
    }

    /// Whether no copy is recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
    }

    /// The bytes the copy recorded at `key` takes; zero when none is.
    #[must_use]
    pub fn weight_of(&self, key: &[u8]) -> u64 {
        self.held.get(key).map_or(0, |e| e.weight)
    }

    /// Record the copy at `key`, of `weight` bytes, with its owner's `tag`,
    /// as the newest fill; a copy recorded before at the key is replaced and
    /// gives up its place in the order.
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
        self.order.insert(filled, key.to_vec());
        self.bytes += weight;
    }

    /// Forget the copy at `key`, if one is recorded: it is gone from the
    /// store.
    pub fn forget(&mut self, key: &[u8]) {
        if let Some(entry) = self.held.remove(key) {
            self.order.remove(&entry.filled);
            self.bytes -= entry.weight;
        }
    }

    /// The oldest recorded copy, left in the book: its key and its owner's
    /// tag. Its owner forgets it once it is gone from the store.
    #[must_use]
    pub fn oldest(&self) -> Option<(&[u8], u64)> {
        let (_, key) = self.order.first_key_value()?;
        let entry = self.held.get(key)?;
        Some((key.as_slice(), entry.tag))
    }
}

#[cfg(test)]
mod tests;
