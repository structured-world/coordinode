//! What an ordered map a transaction stages in allocates for its nodes, told
//! before an insertion makes them.

use coordinode_core::budget::{
    TREE_PLACES, tree_bytes, tree_leaf_bytes, tree_least_bytes, tree_path_bytes,
};

/// Bytes the nodes of a map take that never held more than `len` entries, at
/// most, and those of one node on each of its levels.
fn most<K, V>(len: usize) -> (usize, usize) {
    // Not fewer than once: a full node has not split yet.
    if len == TREE_PLACES {
        let only = tree_leaf_bytes::<K, V>() as usize;
        return (only, only);
    }
    // Nodes this process holds: their size is a usize.
    (
        tree_bytes::<K, V>(len) as usize,
        tree_path_bytes::<K, V>(len) as usize,
    )
}

/// Bytes the nodes of a map of `len` entries take at least.
fn fewest<K, V>(len: usize) -> usize {
    tree_least_bytes::<K, V>(len) as usize
}

/// What the running statement paid for the nodes of one map. A map does not
/// tell its nodes, so they are bounded by its entries: a statement's own are
/// at most those the map can have, without those that were there before it,
/// and at most one on each level for every entry it added. Nodes paid for
/// stay so until the statement ends, and are used again for nothing.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TreeRoom {
    /// Bytes of nodes left from before the statement, at least.
    before: usize,
    added: usize,
    paid: usize,
}

impl TreeRoom {
    /// Of a statement that finds `len` entries in the map.
    pub(crate) fn found<K, V>(len: usize) -> Self {
        Self {
            before: fewest::<K, V>(len),
            ..Self::default()
        }
    }

    /// Bytes to pay before one more entry is added to the `len` held; nothing
    /// while the nodes paid for are enough.
    pub(crate) fn growth<K, V>(&self, len: usize) -> usize {
        let (all, levels) = most::<K, V>(len + 1);
        let each = (self.added + 1) * levels;
        // The nodes found are among all of them, unless the map was emptied
        // from outside: then none of its own are known beyond what it added.
        let own = all
            .checked_sub(self.before)
            .map_or(each, |own| own.min(each));
        // With fewer entries than it had once, nodes paid for are free.
        own - self.paid.min(own)
    }

    /// An entry was added, and the `growth` it needed paid.
    pub(crate) fn add(&mut self, growth: usize) {
        self.added += 1;
        self.paid += growth;
    }

    /// An entry of the `len` held was removed: with it at most a node of each
    /// level.
    pub(super) fn remove<K, V>(&mut self, len: usize) {
        let (_, levels) = most::<K, V>(len);
        // Zero is the least a map found can have left.
        self.before -= levels.min(self.before);
    }
}

#[cfg(test)]
mod tests;
