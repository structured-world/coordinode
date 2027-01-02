use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, QueryBudget};

use super::{AHEAD, ReadMemory};

fn memory(limit: u64) -> (Arc<QueryBudget>, ReadMemory) {
    let budget = Arc::new(QueryBudget::new(limit));
    let charge = budget.hold_for_query(0).unwrap();
    (budget, ReadMemory::new(charge))
}

/// Small items spend one block of the query's memory: the query is asked for
/// the first of them and not again. Bug prevented: a change of the shared
/// counter for every text and row read.
#[test]
fn small_items_spend_one_block() {
    let (budget, mut memory) = memory(1 << 20);
    memory.keep(8).unwrap();
    let block = budget.memory_used();
    assert_eq!(block, AHEAD + 8);
    for _ in 0..100 {
        memory.keep(8).unwrap();
        memory.row(100).unwrap();
        memory.visited();
    }
    assert_eq!(budget.memory_used(), block);
    memory.settle();
    assert_eq!(budget.memory_used(), 101 * 8, "only what is kept");
}

/// What fits the limit exactly is not refused for the block that does not,
/// and one byte more is. Bug prevented: the last bytes of a query lost to the
/// size of a block.
#[test]
fn a_block_that_does_not_fit_refuses_nothing_that_does() {
    let limit = AHEAD / 2;
    let (budget, mut memory) = memory(limit);
    memory.keep(limit - 10).unwrap();
    memory.row(10).unwrap();
    assert_eq!(budget.memory_used(), limit);
    assert!(matches!(memory.keep(1), Err(BudgetStop::Memory { .. })));
    // The row is gone: its bytes are there for what is kept.
    memory.row(0).unwrap();
    memory.keep(10).unwrap();
    assert_eq!(budget.memory_used(), limit);
}

/// At the limit a plain node costs its decode alone, and the first version of
/// a temporal one its decode and one place more, for a list of one: a byte
/// less refuses it. With room to spare the list takes four places and pays
/// for four. Bug prevented: a fixed share for each version, less than the
/// list allocates for the first, and paid for nodes that have no versions.
#[test]
fn a_version_pays_for_the_place_its_list_takes() {
    use coordinode_core::graph::node::NodeRecord;
    use coordinode_core::schema::label_id::LabelId;

    use super::super::{FindError, Versions};

    let stored = NodeRecord::new(LabelId::new(7).unwrap())
        .to_msgpack()
        .unwrap();
    let bound = NodeRecord::decode_bound(&stored).unwrap() as u64;
    let place = size_of::<(i64, NodeRecord)>() as u64;
    let refused = |outcome: Result<NodeRecord, FindError>| {
        matches!(
            outcome.unwrap_err(),
            FindError::Budget(BudgetStop::Memory { .. })
        )
    };

    let (_budget, mut plain) = memory(bound);
    plain.decode(&stored, None).unwrap();
    let (_budget, mut plain) = memory(bound - 1);
    assert!(refused(plain.decode(&stored, None)));

    for (limit, places) in [(bound + place, 1), (bound + 4 * place, 4)] {
        let (budget, mut reading) = memory(limit);
        let mut versions = Versions::new();
        let record = reading.decode(&stored, Some(&mut versions)).unwrap();
        assert_eq!(versions.capacity(), places);
        versions.push((0, record));
        assert_eq!(versions.capacity(), places, "no room taken past the charge");
        let held = versions[0].1.held_bytes() - size_of::<NodeRecord>() as u64;
        assert_eq!(reading.visiting, places as u64 * place + held);
        drop(versions);
        reading.settle();
        assert_eq!(budget.memory_used(), 0, "returned with the node");
    }
    let (_budget, mut reading) = memory(bound + place - 1);
    let mut versions = Versions::new();
    assert!(refused(reading.decode(&stored, Some(&mut versions))));
    assert_eq!(versions.capacity(), 0, "refused before it was allocated");
}

/// A list pays for its capacity, not for what is in it: emptied, it keeps its
/// charge, filled again it takes no more, and dropped it returns all. Without
/// room to double it takes what is needed. Bug prevented: slots returned to
/// the query that the list still owned.
#[test]
fn a_list_pays_for_its_capacity() {
    let slot = size_of::<u64>() as u64;
    let (budget, mut memory) = memory(1000 * slot);
    let mut list: Vec<u64> = Vec::new();
    let fill = |memory: &mut ReadMemory, list: &mut Vec<u64>| {
        for item in 0..100 {
            memory.room_for(list, 1).unwrap();
            list.push(item);
        }
        memory.settle();
        assert_eq!(budget.memory_used(), list.capacity() as u64 * slot);
        list.capacity()
    };
    let grown = fill(&mut memory, &mut list);
    list.clear();
    assert_eq!(budget.memory_used(), grown as u64 * slot, "still owned");
    assert_eq!(fill(&mut memory, &mut list), grown);

    memory.room_for(&mut list, 350).unwrap();
    assert_eq!(list.capacity(), 450);
    memory.keep(100 * slot).unwrap();
    memory.room_for(&mut list, 350).unwrap();
    assert_eq!(list.capacity(), 450, "there already");
    // Beside the 550 slots held, 451 are one more than the limit.
    assert!(memory.room_for(&mut list, 351).is_err());
    assert_eq!(list.capacity(), 450, "refused before it grew");
    memory.let_go(slot);
    memory.room_for(&mut list, 351).unwrap();
    assert_eq!(list.capacity(), 451, "not doubled");

    memory.let_go(99 * slot);
    memory.drop_list(list);
    memory.settle();
    assert_eq!(budget.memory_used(), 0);
}

/// A row changed by its transaction is held as changed, and only a change of
/// that row is looked at; without room for the change it is refused. Bug
/// prevented: what the change added was held uncounted, or what it removed
/// stayed counted for the rest of the search.
#[test]
fn a_changed_row_is_held_as_changed() {
    use coordinode_core::graph::doc_delta::{DocDelta, PathTarget};
    use coordinode_core::graph::node::{NodeId, NodeRecord, encode_node_key};
    use coordinode_core::graph::types::Value;
    use coordinode_core::schema::label_id::LabelId;
    use coordinode_core::txn::timestamp::Timestamp;
    use coordinode_storage::engine::transaction::Transaction;

    use super::super::FindError;

    let fixture = coordinode_test_fixtures::engine_for_logic();
    let mut txn = Transaction::begin(&fixture.engine, None, Timestamp::from_raw(1));
    let set = |text: String| {
        let delta = DocDelta::SetProperty {
            target: PathTarget::PropField(1),
            key: None,
            value: Value::String(text),
        };
        delta.encode().unwrap()
    };
    let keys = [1, 2, 3].map(|id| encode_node_key(0, NodeId::from_raw(id)));
    for (key, delta) in keys
        .iter()
        .zip([set("long".repeat(1024)), set(String::new()), vec![0xff]])
    {
        txn.note_node_basis(key, Some(&[])).unwrap();
        txn.push_node_delta(key.clone(), delta).unwrap();
    }
    let mut record = NodeRecord::new(LabelId::new(7).unwrap());
    record.set(1, Value::String("text".repeat(16)));
    let stored = record.to_msgpack().unwrap();
    let own = size_of::<NodeRecord>() as u64;

    let (budget, mut reading) = memory(1 << 20);
    for (key, length) in keys.iter().zip([4096, 0]) {
        reading.row(stored.len() as u64).unwrap();
        let mut read = reading.decode(&stored, None).unwrap();
        reading.apply_own_deltas(&txn, key, &mut read).unwrap();
        let Some(Value::String(text)) = read.get(1) else {
            unreachable!("{read:?}");
        };
        assert_eq!(text.len(), length);
        assert_eq!(reading.visiting, read.held_bytes() - own);
        assert!(budget.memory_used() >= reading.visiting + stored.len() as u64);
        reading.visited();
    }
    let mut read = reading.decode(&stored, None).unwrap();
    let other = encode_node_key(0, NodeId::from_raw(4));
    reading.apply_own_deltas(&txn, &other, &mut read).unwrap();
    assert_eq!(read, record, "no change of its own");
    assert!(matches!(
        reading.apply_own_deltas(&txn, &keys[2], &mut read),
        Err(FindError::Failed(_))
    ));
    reading.settle();
    assert_eq!(budget.memory_used(), 0);

    let bound = NodeRecord::decode_bound(&stored).unwrap() as u64;
    let (budget, mut reading) = memory(bound + 64);
    let mut read = reading.decode(&stored, None).unwrap();
    assert!(matches!(
        reading.apply_own_deltas(&txn, &keys[0], &mut read),
        Err(FindError::Budget(BudgetStop::Memory { .. }))
    ));
    drop(read);
    reading.settle();
    assert_eq!(budget.memory_used(), 0, "a refused change is let go of");
}
