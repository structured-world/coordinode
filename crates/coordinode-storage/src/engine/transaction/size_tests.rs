//! The size of what a transaction buffers: kept as the buffers change in one
//! asked to keep it, against the buffers themselves after each kind of
//! change, and not kept in any other.

use super::{
    CommitContext, Partition, SoughtMatch, StorageEngine, StorageSnapshot, Timestamp,
    TimestampOracle, Transaction,
};
use crate::engine::config::StorageConfig;
use coordinode_core::graph::node::{NodeId, encode_node_key};
use coordinode_core::txn::sought::SoughtNode;
use coordinode_core::txn::write_concern::WriteConcern;
use std::sync::Arc;
use tempfile::TempDir;

fn store() -> (StorageEngine, Arc<TimestampOracle>, TempDir) {
    let dir = TempDir::new().expect("dir");
    let oracle = Arc::new(TimestampOracle::new());
    let config = StorageConfig::single_directory(dir.path());
    let engine = StorageEngine::open_with_oracle(&config, oracle.clone()).expect("open");
    (engine, oracle, dir)
}

fn ordinary<'a>(engine: &'a StorageEngine, oracle: &'a TimestampOracle) -> Transaction<'a> {
    let view = engine.snapshot();
    Transaction::new(engine, Some(oracle), Timestamp::from_raw(view), Some(view))
}

/// A transaction that keeps its size.
fn keeping<'a>(engine: &'a StorageEngine, oracle: &'a TimestampOracle) -> Transaction<'a> {
    let mut state = ordinary(engine, oracle).into_state();
    state.keep_buffered_size();
    Transaction::resume(engine, Some(oracle), state)
}

/// The size counted from the buffers. Table rows are counted apart.
fn walked(txn: &Transaction<'_>) -> usize {
    let writes: usize = txn
        .write_buffer
        .iter()
        .map(|((_, key), value)| key.len() + value.as_ref().map_or(0, Vec::len))
        .sum();
    let adjacency: usize = txn.merge_adj_ops.iter().map(|(key, _)| key.len() + 8).sum();
    let deltas: usize = txn
        .merge_node_deltas
        .iter()
        .map(|(key, operand)| key.len() + operand.len())
        .sum();
    let protected: usize = txn
        .protected_reads
        .keys()
        .map(|(_, key)| key.len() + size_of::<StorageSnapshot>())
        .sum();
    let sought: usize = txn
        .sought_absent
        .iter()
        .map(|pattern| usize::try_from(pattern.held_bytes()).expect("a size in memory"))
        .sum();
    writes + adjacency + deltas + protected + sought
}

/// The kept size is the walked one, and changed by `by` since `before`.
fn assert_changed(txn: &Transaction<'_>, before: &mut usize, by: isize, what: &str) {
    assert_eq!(txn.held_bytes, Some(walked(txn)), "{what}");
    assert_eq!(txn.held_bytes, before.checked_add_signed(by), "{what}");
    *before = walked(txn);
}

fn node(id: u64) -> Vec<u8> {
    encode_node_key(0, NodeId::from_raw(id))
}

/// A pattern no node was found of, and the bytes it holds.
fn absent() -> (SoughtMatch, usize) {
    let pattern = SoughtNode::new(vec!["User".to_owned()], Vec::new()).expect("a pattern");
    let pattern = SoughtMatch::Node(pattern);
    let held = usize::try_from(pattern.held_bytes()).expect("a size in memory");
    assert!(held > 0);
    (pattern, held)
}

/// A key counts once with the value it holds now, whatever it held before,
/// and a tombstone counts its key alone.
#[test]
fn a_replaced_write_counts_what_it_holds_now() {
    let (engine, oracle, _dir) = store();
    let mut txn = keeping(&engine, &oracle);
    let mut size = 0;
    assert_changed(&txn, &mut size, 0, "nothing buffered");
    txn.put(Partition::Schema, b"key", b"value").expect("put");
    assert_changed(&txn, &mut size, 8, "a new key");
    txn.put(Partition::Schema, b"key", b"longer value")
        .expect("put");
    assert_changed(&txn, &mut size, 7, "a longer value");
    txn.put(Partition::Schema, b"key", b"v").expect("put");
    assert_changed(&txn, &mut size, -11, "a shorter value");
    txn.put(Partition::Idx, b"key", b"").expect("put");
    assert_changed(&txn, &mut size, 3, "the same key of another partition");
    txn.delete(Partition::Schema, b"key").expect("delete");
    assert_changed(&txn, &mut size, -1, "a tombstone over a value");
    txn.delete(Partition::Schema, b"key").expect("delete");
    assert_changed(&txn, &mut size, 0, "a tombstone over a tombstone");
    txn.delete(Partition::Schema, b"other").expect("delete");
    assert_changed(&txn, &mut size, 5, "a tombstone of a new key");
    txn.put(Partition::Schema, b"key", b"back").expect("put");
    assert_changed(&txn, &mut size, 4, "a value over a tombstone");
}

/// A protected read counts once however often it is read again, each absent
/// pattern counts what it holds, and operands go with their list or node.
#[test]
fn reads_patterns_and_operands_count_while_they_are_held() {
    let (engine, oracle, _dir) = store();
    let mut txn = keeping(&engine, &oracle);
    let mut size = 0;
    let entry = isize::try_from(3 + size_of::<StorageSnapshot>()).expect("small");
    txn.protect_key(Partition::Node, b"key".to_vec());
    assert_changed(&txn, &mut size, entry, "a protected read");
    txn.protect_key(Partition::Node, b"key".to_vec());
    assert_changed(&txn, &mut size, 0, "the same read again");

    let (pattern, held) = absent();
    txn.depend_on_absence(pattern).expect("within the budget");
    let held = isize::try_from(held).expect("small");
    assert_changed(&txn, &mut size, held, "an absent pattern");

    txn.merge_adj_add(b"list-1", 7);
    txn.merge_adj_remove(b"list-1", 8);
    txn.merge_adj_add(b"list-22", 7);
    assert_changed(&txn, &mut size, 14 + 14 + 15, "adjacency operands");
    txn.drop_adj_merges(b"list-3");
    assert_changed(&txn, &mut size, 0, "a list with no operands");
    txn.drop_adj_merges(b"list-1");
    assert_changed(&txn, &mut size, -28, "the operands of one list");

    let staged = isize::try_from(node(1).len() + 7).expect("small");
    for id in [1, 2, 1] {
        txn.push_node_delta(node(id), b"operand".to_vec())
            .expect("stage");
        assert_changed(&txn, &mut size, staged, "a node operand");
    }
    txn.drop_node_deltas(&node(9));
    assert_changed(&txn, &mut size, 0, "a node with no operands");
    txn.drop_node_deltas(&node(1));
    assert_changed(&txn, &mut size, -2 * staged, "the operands of one node");
}

/// Under the budget of a later statement the size still tells what is held,
/// by any statement, and a write the budget refuses counts nothing, whichever
/// buffer it was meant for.
#[test]
fn a_write_refused_by_the_budget_counts_nothing() {
    use coordinode_core::budget::QueryBudget;
    let (engine, oracle, _dir) = store();
    let mut txn = keeping(&engine, &oracle);
    let mut size = 0;
    txn.put(Partition::Schema, b"key", b"value").expect("put");
    txn.merge_adj_add(b"list", 7);
    assert_changed(&txn, &mut size, 8 + 12, "the first statement");

    txn.charge_writes_to(Some(Arc::new(QueryBudget::new(1 << 20))));
    txn.put(Partition::Schema, b"key", b"v").expect("put");
    assert_changed(&txn, &mut size, -4, "a value of the statement before");
    txn.merge_adj_add(b"list", 8);
    assert_changed(&txn, &mut size, 12, "an operand of both statements' list");
    txn.drop_adj_merges(b"list");
    assert_changed(&txn, &mut size, -24, "the operands of both statements");

    let large = vec![0; 2 << 20];
    let refused = txn.put(Partition::Schema, b"key", &large);
    assert!(refused.is_err(), "a write past the budget");
    assert!(txn.delete(Partition::Schema, b"key").is_err());
    assert!(txn.depend_on_absence(absent().0).is_err());
    // These tell of the refusal at the end of the statement.
    txn.push_node_delta(node(1), b"operand".to_vec())
        .expect("recorded");
    txn.merge_adj_add(b"list", 9);
    txn.merge_adj_remove(b"list", 9);
    assert_changed(&txn, &mut size, 0, "refused writes");
}

/// The size goes with the buffers when a transaction is parked, by either way
/// of parking it, and goes on from there when it is resumed.
#[test]
fn a_kept_size_is_parked_with_the_buffers() {
    let (engine, oracle, _dir) = store();
    let mut txn = keeping(&engine, &oracle);
    txn.put(Partition::Schema, b"key", b"value").expect("put");
    txn.merge_adj_add(b"list", 7);
    let state = txn.take_state();
    assert_eq!((state.held_bytes, state.buffered_bytes()), (Some(20), 20));
    drop(txn);

    let mut txn = Transaction::resume(&engine, Some(&oracle), state);
    let mut size = 20;
    txn.put(Partition::Schema, b"key", b"v").expect("put");
    assert_changed(&txn, &mut size, -4, "a replacement after the resume");
    let state = txn.into_state();
    assert_eq!((state.held_bytes, state.buffered_bytes()), (Some(16), 16));
}

/// A transaction nobody asked to keep its size, as a statement of its own,
/// keeps none through every kind of write and through being parked and
/// resumed for the rest of its statement. Its state still tells its size,
/// from the buffers, and one asked to keep it goes on from there.
#[test]
fn an_ordinary_transaction_keeps_no_size() {
    let (engine, oracle, _dir) = store();
    let mut txn = ordinary(&engine, &oracle);
    let (pattern, held) = absent();
    txn.put(Partition::Schema, b"key", b"value").expect("put");
    txn.put(Partition::Schema, b"key", b"v").expect("put");
    txn.delete(Partition::Schema, b"other").expect("delete");
    txn.protect_key(Partition::Node, b"key".to_vec());
    txn.depend_on_absence(pattern).expect("within the budget");
    txn.merge_adj_add(b"list", 7);
    assert_eq!(txn.held_bytes, None);
    let state = txn.take_state();
    assert_eq!(state.held_bytes, None);
    let mut txn = Transaction::resume(&engine, Some(&oracle), state);
    txn.push_node_delta(node(1), b"operand".to_vec())
        .expect("stage");
    assert_eq!(txn.held_bytes, None);

    let mut state = txn.into_state();
    let size = 4 + 5 + 3 + size_of::<StorageSnapshot>() + held + 12 + node(1).len() + 7;
    assert_eq!((state.held_bytes, state.buffered_bytes()), (None, size));
    state.keep_buffered_size();
    let mut txn = Transaction::resume(&engine, Some(&oracle), state);
    let mut before = size;
    txn.drop_node_deltas(&node(1));
    let freed = isize::try_from(node(1).len() + 7).expect("small");
    assert_changed(&txn, &mut before, -freed, "kept from here on");
}

/// The commit, which nobody asks for a size, keeps none.
#[test]
fn a_commit_stops_keeping_the_size() {
    let (engine, oracle, _dir) = store();
    let mut txn = keeping(&engine, &oracle);
    txn.put(Partition::Schema, b"key", b"value").expect("put");
    let ctx = CommitContext {
        write_concern: &WriteConcern::default(),
        pipeline: None,
        id_gen: None,
    };
    txn.commit(&ctx).expect("commit");
    assert_eq!(txn.held_bytes, None);
    assert_eq!(txn.into_state().buffered_bytes(), 0);
}
