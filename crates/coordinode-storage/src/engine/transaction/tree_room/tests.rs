use super::*;

type Key = [u64; 4];
type Held = [u64; 3];

const LEAF: usize = tree_leaf_bytes::<Key, Held>() as usize;
/// A split of a full leaf makes the second one and one above both.
const BRANCH: usize = tree_path_bytes::<Key, Held>(TREE_PLACES + 1) as usize - LEAF;

/// Add an entry to the `len` held, and tell what it paid.
fn add(room: &mut TreeRoom, len: usize) -> usize {
    let growth = room.growth::<Key, Held>(len);
    room.add(growth);
    growth
}

/// The first entry pays a whole node, the ten after it nothing, and the one
/// that splits it the second node and the one above both.
#[test]
fn a_map_is_paid_for_by_the_node() {
    let mut room = TreeRoom::found::<Key, Held>(0);
    assert_eq!(add(&mut room, 0), LEAF);
    for len in 1..TREE_PLACES {
        assert_eq!(add(&mut room, len), 0, "{len} held");
    }
    assert_eq!(add(&mut room, TREE_PLACES), LEAF + BRANCH);
}

/// The nodes a statement finds are not its own to pay: its first entry pays
/// for a split of one node on each level at most, however large the map is.
#[test]
fn a_large_map_found_costs_the_next_statement_its_own_nodes() {
    const FOUND: usize = 1_000_000;
    let mut room = TreeRoom::found::<Key, Held>(FOUND);
    let first = add(&mut room, FOUND);
    assert!(first >= LEAF, "a full node may split");
    assert!(first <= LEAF + 9 * BRANCH, "{first} for one entry");
}

/// However many entries follow, a statement pays for no more than the nodes
/// the map can have without those it found.
#[test]
fn a_statement_pays_for_no_more_than_the_map_can_hold() {
    const FOUND: usize = 1000;
    let mut room = TreeRoom::found::<Key, Held>(FOUND);
    let paid: usize = (FOUND..10 * FOUND).map(|len| add(&mut room, len)).sum();
    let (all, _) = most::<Key, Held>(10 * FOUND);
    assert_eq!(paid, all - fewest::<Key, Held>(FOUND));
}

/// Adding and removing the same entry over and over pays once.
#[test]
fn a_place_left_is_used_again_for_nothing() {
    let mut room = TreeRoom::found::<Key, Held>(0);
    assert_eq!(add(&mut room, 0), LEAF);
    for _ in 0..100 {
        room.remove::<Key, Held>(1);
        assert_eq!(add(&mut room, 0), 0);
    }
}

/// Nodes freed by removing what the statement found are no longer there for
/// what it adds: it pays for those it makes in their place.
#[test]
fn nodes_removed_are_paid_for_when_they_are_made_again() {
    const FOUND: usize = 1000;
    let mut room = TreeRoom::found::<Key, Held>(FOUND);
    for len in (1..=FOUND).rev() {
        room.remove::<Key, Held>(len);
    }
    let paid: usize = (0..FOUND).map(|len| add(&mut room, len)).sum();
    assert_eq!(paid, most::<Key, Held>(FOUND).0);
}
