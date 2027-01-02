use super::*;
use coordinode_core::budget::{BudgetStop, QueryBudget};

/// Asking for a column by its two parts finds what asking for the joined name
/// does, whichever columns stand around it. Bug prevented: parts compared in
/// another order than the names lie in, where a name one part begins, or one
/// with a character before or after the dot, sends the search the wrong way.
#[test]
fn a_column_is_found_by_its_parts_as_by_its_name() {
    let parts = ["", "a", "ab", "a.b", "a-", "a/", "a!", "b", "é", "a.", ".a"];
    let whole = parts.iter().map(|name| (*name).to_string());
    let joined = parts
        .iter()
        .flat_map(|variable| parts.iter().map(move |name| column_name(variable, name)));
    let names: std::collections::BTreeSet<String> = whole.chain(joined).collect();
    let names: Vec<String> = names.into_iter().collect();
    // Every column, then every other one, the rest being asked for in vain.
    for step in [1, 2, 3] {
        let row: Row = names
            .iter()
            .step_by(step)
            .enumerate()
            .map(|(at, name)| (name.clone(), Value::Int(at as i64)))
            .collect();
        for variable in parts {
            for name in parts {
                let expected = row.get(&column_name(variable, name));
                assert_eq!(
                    property(&row, variable, name),
                    expected,
                    "{variable}.{name}"
                );
            }
        }
    }
}

/// A property column is found by its variable and name, short or long.
#[test]
fn a_property_column_is_found_by_variable_and_name() {
    let long = "p".repeat(4_096);
    let mut row = Row::new();
    row.insert("n.title".to_string(), Value::String("t".into()));
    row.insert(format!("n.{long}"), Value::Int(7));
    row.insert("n".to_string(), Value::Int(1));
    assert_eq!(
        property(&row, "n", "title"),
        Some(&Value::String("t".into()))
    );
    assert_eq!(property(&row, "n", &long), Some(&Value::Int(7)));
    assert_eq!(property(&row, "n", "missing"), None);
    assert_eq!(property(&row, "m", "title"), None);
}

/// A column's key is charged before it is made, so the bytes known in advance
/// must be what keeping the made key counts, for names short and long.
#[test]
fn a_column_key_is_charged_what_keeping_it_counts() {
    for name in ["", "x", "title", &"p".repeat(4_096)] {
        let column = column_name("n", name);
        assert_eq!(column, format!("n.{name}"));
        assert_eq!(column_name_bytes("n", name), column.capacity() as u64);
    }
}

/// A row pays for its tree nodes when a column makes it grow one, not a share
/// per column, so it holds what is counted for it at every width, and a
/// column that takes the place of another makes it grow nothing. Bug
/// prevented: a narrow row was counted by its columns alone, a fraction of the
/// node each row has.
#[test]
fn a_row_is_paid_for_by_the_nodes_it_has() {
    let budget = QueryBudget::new(u64::MAX);
    let mut kept = budget.empty_charge();
    let mut row = Row::new();
    for column in 0..200 {
        let value = Value::String("v".repeat(column));
        kept.grow(value.allocated_bytes()).unwrap();
        keep_column(&mut row, &format!("n.c{column}"), value, &mut kept).unwrap();
        assert_eq!(
            kept.bytes(),
            row_columns_bytes(&row),
            "{} columns",
            column + 1
        );
    }
    for column in [0, 11, 199] {
        let value = Value::String("w".repeat(7));
        kept.grow(value.allocated_bytes()).unwrap();
        keep_column(&mut row, &format!("n.c{column}"), value, &mut kept).unwrap();
        assert_eq!(
            kept.bytes(),
            row_columns_bytes(&row),
            "column {column} replaced"
        );
    }
}

/// The index is charged before it allocates, so the charge must cover what
/// the hash table and the link list actually hold for every size: a bound
/// below the table's real buckets would let a statement keep memory its
/// limit does not count.
#[test]
fn the_index_charge_covers_what_it_allocates() {
    for positions in (0..2_000).chain([4_095, 4_096, 65_536, 100_000]) {
        let budget = QueryBudget::new(u64::MAX);
        let mut charge = budget.empty_charge();
        let mut index = DistinctIndex::default();
        index.reserve(positions, &mut charge).unwrap();
        // hashbrown holds at most 7/8 of its buckets, a power of two.
        let cap = index.heads.capacity();
        let buckets = if cap == 0 {
            0
        } else if cap < 8 {
            cap + 1
        } else {
            (cap * 8 / 7).next_power_of_two()
        };
        let held = buckets * (core::mem::size_of::<(u64, usize)>() + 1)
            + if buckets == 0 { 0 } else { 16 }
            + index.previous.capacity() * core::mem::size_of::<usize>();
        assert!(cap >= positions, "room for {positions}: capacity {cap}");
        assert!(
            charge.bytes() >= held as u64,
            "{positions} positions: charged {} for {held} held",
            charge.bytes()
        );
    }
}

/// Room made in steps is charged in steps, never twice and never short: the
/// running charge equals the bound for the total room.
#[test]
fn the_index_charges_growth_once() {
    let budget = QueryBudget::new(u64::MAX);
    let mut charge = budget.empty_charge();
    let mut index = DistinctIndex::default();
    index.reserve(10, &mut charge).unwrap();
    for hash in 0..10 {
        index.keep(hash);
    }
    // Room is counted from the kept positions: no new room, no new charge.
    index.reserve(0, &mut charge).unwrap();
    assert_eq!(charge.bytes(), DistinctIndex::bytes_for(10));
    index.reserve(990, &mut charge).unwrap();
    assert_eq!(charge.bytes(), DistinctIndex::bytes_for(1_000));
}

/// An index that grows with what it keeps is paid for before it allocates, at
/// every size, and takes room for what it keeps alone. Refused, it has what it
/// had. Bug prevented: a few groups of a million rows paid for a million.
#[test]
fn a_growing_index_pays_for_what_it_keeps() {
    let budget = QueryBudget::new(u64::MAX);
    let mut charge = budget.empty_charge();
    let mut index = DistinctIndex::default();
    for at in 0..2_000 {
        // Each hash twice: a second position under one is linked to the first.
        let hash = at as u64 / 2;
        assert_eq!(index.keep_growing(hash, &mut charge).unwrap(), at);
        let cap = index.heads.capacity();
        let buckets = if cap < 8 {
            cap + 1
        } else {
            (cap * 8 / 7).next_power_of_two()
        };
        let held = buckets * (core::mem::size_of::<(u64, usize)>() + 1)
            + 16
            + index.previous.capacity() * core::mem::size_of::<usize>();
        assert!(
            charge.bytes() >= held as u64,
            "{at}: charged {} for {held} held",
            charge.bytes()
        );
        assert!(
            charge.bytes() <= 4 * DistinctIndex::bytes_for(at + 4),
            "{at}: charged {}",
            charge.bytes()
        );
    }
    assert_eq!(index.sharing(7).collect::<Vec<_>>(), [15, 14]);

    let small = QueryBudget::new(1_000);
    let mut charge = small.empty_charge();
    let mut index = DistinctIndex::default();
    let refused = (0..1_000).find(|&hash| index.keep_growing(hash, &mut charge).is_err());
    let at = refused.unwrap() as usize;
    assert!(at > 0);
    assert_eq!(index.previous.len(), at);
    assert_eq!(index.sharing(0).collect::<Vec<_>>(), [0]);
    assert_eq!(index.sharing(at as u64).count(), 0);
}

/// A limit the index would pass refuses it before anything is allocated.
#[test]
fn the_index_is_refused_past_the_limit() {
    let budget = QueryBudget::new(1_000);
    let mut charge = budget.empty_charge();
    let mut index = DistinctIndex::default();
    assert!(index.reserve(10_000, &mut charge).is_err());
    assert_eq!(index.heads.capacity(), 0);
    assert_eq!(index.previous.capacity(), 0);
}

/// Items with one hash are told apart by the comparison, and a later equal
/// item finds the kept one: correctness does not rest on the hash. A
/// comparison that is stopped ends the search, with no item found or passed
/// over.
#[test]
fn colliding_hashes_are_compared() {
    let budget = QueryBudget::new(u64::MAX);
    let mut charge = budget.empty_charge();
    let mut index = DistinctIndex::default();
    index.reserve(3, &mut charge).unwrap();
    let kept = ["a", "b"];
    let find =
        |index: &DistinctIndex, item: &str| index.find(7, |k| Ok::<_, BudgetStop>(kept[k] == item));
    for (at, item) in kept.iter().enumerate() {
        assert_eq!(find(&index, item).unwrap().0, None);
        assert_eq!(index.keep(7), at);
    }
    assert_eq!(find(&index, "a"), Ok((Some(0), 2)));
    assert_eq!(find(&index, "c"), Ok((None, 2)));
    let mut asked = 0;
    let stopped = index.find(7, |_| {
        asked += 1;
        Err(BudgetStop::Cancelled)
    });
    assert_eq!((stopped, asked), (Err(BudgetStop::Cancelled), 1));
}

/// A set is paid for as the one table it is: growing charges the new table
/// before it is made and gives the old one back, and an item it has already
/// costs nothing. One that does not fit is refused with the set as it was.
#[test]
fn a_charged_set_pays_for_its_table() {
    let budget = QueryBudget::new(u64::MAX);
    let mut table = budget.empty_charge();
    let mut set = rustc_hash::FxHashSet::default();
    for i in 0..1_000_u64 {
        assert!(insert_distinct_charged(&mut set, i, &mut table).unwrap());
        let paid = table.bytes();
        assert!(!insert_distinct_charged(&mut set, i, &mut table).unwrap());
        assert_eq!(table.bytes(), paid);
        // One slot and one control byte for each of the buckets, of which
        // seven of eight can be taken.
        assert!(paid >= (set.capacity() / 7 * 8 * 9) as u64, "{paid} at {i}");
        assert!(
            paid <= table_bytes::<u64>(2 * set.len().max(3)),
            "{paid} at {i}"
        );
    }

    let small = QueryBudget::new(table_bytes::<u64>(3));
    let mut table = small.empty_charge();
    let mut set = rustc_hash::FxHashSet::default();
    let mut refused = None;
    for i in 0..100_u64 {
        if let Err(stop) = insert_distinct_charged(&mut set, i, &mut table) {
            refused = Some((i, stop));
            break;
        }
    }
    let (at, stop) = refused.unwrap();
    assert!(matches!(stop, BudgetStop::Memory { .. }), "{stop}");
    assert_eq!(set.len() as u64, at);
    assert!(at >= 3);
}

/// Every position kept under a hash is given, the latest first, and none kept
/// under another.
#[test]
fn positions_sharing_a_hash_are_all_given() {
    let budget = QueryBudget::new(u64::MAX);
    let mut charge = budget.empty_charge();
    let mut index = DistinctIndex::default();
    index.reserve(5, &mut charge).unwrap();
    for hash in [7, 8, 7, 7, 9] {
        index.keep(hash);
    }
    assert_eq!(index.sharing(7).collect::<Vec<_>>(), [3, 2, 0]);
    assert_eq!(index.sharing(9).collect::<Vec<_>>(), [4]);
    assert_eq!(index.sharing(1).count(), 0);
}

/// A charged push charges the slots a full list allocates before it grows.
#[test]
fn a_charged_push_covers_the_list_capacity() {
    let budget = QueryBudget::new(u64::MAX);
    let mut charge = budget.empty_charge();
    let mut items: Vec<u64> = Vec::new();
    for i in 0..1_000 {
        push_charged(&mut items, i, &mut charge).unwrap();
        assert!(charge.bytes() >= (items.capacity() * 8) as u64);
    }
    let small = QueryBudget::new(16);
    let mut refused = small.empty_charge();
    let mut list: Vec<u64> = Vec::new();
    assert!(push_charged(&mut list, 1, &mut refused).is_err());
    assert!(list.is_empty());
}

/// The list that is left and the one that takes its place are paid for
/// together while the items move, and the new one alone after. Bug prevented:
/// a push onto a full list paid only for the slots it added.
#[test]
fn a_growing_list_pays_for_both_while_it_moves() {
    let both = (4 + 8) * 8;
    for (limit, fits) in [(both, true), (both - 1, false)] {
        let budget = QueryBudget::new(limit);
        let mut charge = budget.empty_charge();
        let mut items: Vec<u64> = Vec::new();
        for i in 0..4 {
            push_charged(&mut items, i, &mut charge).unwrap();
            assert_eq!(charge.bytes(), 4 * 8, "an ordinary push pays nothing");
        }
        let grown = push_charged(&mut items, 4, &mut charge);
        assert_eq!(grown.is_ok(), fits, "{limit}: {grown:?}");
        assert_eq!(items.len(), if fits { 5 } else { 4 });
        assert_eq!(charge.bytes(), (items.capacity() * 8) as u64);
    }
}
