//! What the nodes of an ordered map take, told by how many entries it has.

use core::mem::size_of;

/// Entries a node of the standard library's B-tree has places for, all of
/// them allocated with the node.
pub const TREE_PLACES: usize = 11;
/// Entries every node but the topmost holds at least, after any split or
/// merge.
const HALF: usize = 5;

/// Bytes of a node without children.
pub const fn tree_leaf_bytes<K, V>() -> u64 {
    // The entries, the link to the parent and two lengths of two bytes.
    let held = TREE_PLACES * (size_of::<K>() + size_of::<V>()) + size_of::<usize>() + 4;
    held.next_multiple_of(size_of::<usize>()) as u64
}

/// Bytes of a node with children.
const fn branch<K, V>() -> u64 {
    tree_leaf_bytes::<K, V>() + ((TREE_PLACES + 1) * size_of::<usize>()) as u64
}

/// The most leaves `len` entries are in, more than none: one entry stands
/// between two neighbours of a level, and a lone leaf may hold any number.
const fn most_leaves(len: usize) -> usize {
    let leaves = (len + 1) / (HALF + 1);
    if leaves == 0 { 1 } else { leaves }
}

/// The most nodes there are above `level` nodes of one level, more than one.
const fn most_above(level: usize) -> usize {
    let above = level / (HALF + 1);
    if above == 0 { 1 } else { above }
}

/// Bytes the nodes of a `BTreeMap` of `len` entries take at most, whatever it
/// held before: entries and unused places alike. What the keys and the values
/// allocate comes beside them.
///
/// It never falls as `len` grows, so the difference of two lengths pays for
/// going from one to the other. A map that lost its last entry may keep a
/// leaf, which this does not count: drop such a map, or go on paying for it.
pub const fn tree_bytes<K, V>(len: usize) -> u64 {
    if len < TREE_PLACES {
        return if len == 0 {
            0
        } else {
            tree_leaf_bytes::<K, V>()
        };
    }
    let leaves = most_leaves(len);
    let (mut level, mut branches) = (leaves, 0);
    while level > 1 {
        level = most_above(level);
        branches += level;
    }
    leaves as u64 * tree_leaf_bytes::<K, V>() + branches as u64 * branch::<K, V>()
}

/// Bytes one node on each level of a map of `len` entries takes, at most:
/// what one entry added or removed can make or free.
pub const fn tree_path_bytes<K, V>(len: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    let (mut level, mut above) = (most_leaves(len), 0);
    while level > 1 {
        level = most_above(level);
        above += 1;
    }
    tree_leaf_bytes::<K, V>() + above * branch::<K, V>()
}

/// Bytes the nodes of a map of `len` entries take at least.
pub const fn tree_least_bytes<K, V>(len: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    let leaves = (len + 1).div_ceil(TREE_PLACES + 1);
    let (mut level, mut branches) = (leaves, 0);
    while level > 1 {
        level = level.div_ceil(TREE_PLACES + 1);
        branches += level;
    }
    leaves as u64 * tree_leaf_bytes::<K, V>() + branches as u64 * branch::<K, V>()
}
