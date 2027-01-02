//! What a statement pays for the memory its writes are staged in, against
//! what that memory is.

use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_core::budget::{BudgetStop, QueryBudget};
use std::sync::Arc;

const ADJ: usize = core::mem::size_of::<(Vec<u8>, AdjOp)>();

struct Store {
    engine: StorageEngine,
    oracle: Arc<TimestampOracle>,
    _dir: tempfile::TempDir,
}

fn open() -> Store {
    let dir = tempfile::TempDir::new().unwrap();
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_with_oracle(&config, Arc::clone(&oracle)).unwrap();
    Store {
        engine,
        oracle,
        _dir: dir,
    }
}

impl Store {
    fn begin(&self) -> Transaction<'_> {
        Transaction::begin(&self.engine, Some(&self.oracle), self.oracle.next())
    }

    /// The transaction goes on as the next statement's.
    fn resumed<'s>(&'s self, txn: Transaction<'_>) -> Transaction<'s> {
        Transaction::resume(&self.engine, Some(&self.oracle), txn.into_state())
    }
}

/// Charge `txn` to a budget of `limit` bytes.
fn charge(txn: &mut Transaction<'_>, limit: usize) -> Arc<QueryBudget> {
    let budget = Arc::new(QueryBudget::new(limit as u64));
    txn.charge_writes_to(Some(Arc::clone(&budget)));
    budget
}

/// Bytes a staged delta of a key and an operand of one byte each holds.
fn small_delta() -> usize {
    NodeDeltas::key_bytes(&vec![b'n']) + 1
}

/// Bytes of map nodes a statement that finds `found` deltas has paid for once
/// it staged `count` more.
fn delta_nodes(found: usize, count: usize) -> usize {
    let mut room = TreeRoom::found::<Vec<u8>, Vec<u8>>(found);
    let mut paid = 0;
    for len in found..found + count {
        let growth = room.growth::<Vec<u8>, Vec<u8>>(len);
        room.add(growth);
        paid += growth;
    }
    paid
}

/// The list operands are staged in is paid for whole, free slots too, at
/// every length, with the list it grows out of beside the one it moves to
/// while it moves. Slots a withdrawn operand leaves stay paid for and are
/// used again for nothing. Bug prevented: a push paid for one slot, while the
/// list took room for as many more as it held.
#[test]
fn a_list_of_operands_is_paid_for_with_its_free_slots() {
    let store = open();
    let mut txn = store.begin();
    let budget = charge(&mut txn, 1 << 20);
    // A key of one byte.
    let held = |txn: &Transaction<'_>| {
        (txn.merge_adj_ops.capacity() * ADJ + txn.merge_adj_ops.len()) as u64
    };
    for at in 0..40 {
        let slots = txn.merge_adj_ops.capacity();
        let before = budget.memory_used();
        txn.merge_adj_add(b"a", at);
        assert_eq!(budget.memory_used(), held(&txn), "{at} operands before");
        if txn.merge_adj_ops.capacity() > slots {
            let both = (txn.merge_adj_ops.capacity() * ADJ) as u64;
            assert!(budget.memory_peak() >= before + both, "{at}: moved unpaid");
        }
    }

    txn.drop_adj_merges(b"a");
    assert!(!txn.has_pending_merges());
    let empty = held(&txn);
    assert!(empty > 0);
    assert_eq!(budget.memory_used(), empty, "the free slots");
    for at in 0..40 {
        txn.merge_adj_remove(b"a", at);
    }
    assert_eq!(budget.memory_used(), empty + 40, "used again");
    assert_eq!(txn.budget_refusal(), None);
}

/// Staged deltas are paid for with the map nodes they lie in, whatever
/// records they change. Nodes withdrawn deltas leave stay paid for and are
/// used again for nothing. Bug prevented: a delta paid for its own bytes
/// alone, or for the node it lies in once more each time it was staged again.
#[test]
fn staged_deltas_are_paid_for_with_the_nodes_they_lie_in() {
    let store = open();
    let mut txn = store.begin();
    for node in [b"m", b"n"] {
        txn.note_node_basis(node, Some(&[])).unwrap();
    }
    let budget = charge(&mut txn, 1 << 20);
    for round in 0..2 {
        for at in 0..40_u8 {
            let node = b"mn"[usize::from(at % 2)];
            txn.push_node_delta(vec![node], vec![at]).unwrap();
            let count = usize::from(at) + 1;
            let nodes = delta_nodes(0, if round == 0 { count } else { 40 });
            let held = nodes + count * small_delta();
            assert_eq!(budget.memory_used(), held as u64, "{round}: {count}");
        }
        txn.drop_node_deltas(b"n");
        let held = delta_nodes(0, 40) + 20 * small_delta();
        assert_eq!(budget.memory_used(), held as u64, "those of m are left");
        txn.drop_node_deltas(b"m");
        assert!(!txn.has_pending_merges());
        assert_eq!(budget.memory_used(), delta_nodes(0, 40) as u64);
    }
    assert_eq!(txn.budget_refusal(), None);
}

/// What an earlier statement paid for gives the next one nothing: the places
/// it left are used for nothing, a full list or map moves on at the next
/// statement's cost alone, and only what that staged itself is given back.
#[test]
fn what_the_next_statement_grows_is_paid_for_by_it_alone() {
    let store = open();
    let mut txn = store.begin();
    for node in [b"n", b"m"] {
        txn.note_node_basis(node, Some(&[])).unwrap();
    }
    let first = charge(&mut txn, 1 << 20);
    for at in 0..3 {
        txn.push_node_delta(vec![b'n'], vec![at]).unwrap();
        txn.merge_adj_add(b"a", u64::from(at));
    }
    let paid_first = first.memory_used();
    let mut txn = store.resumed(txn);
    let second = charge(&mut txn, 1 << 20);

    txn.merge_adj_add(b"b", 3);
    assert_eq!(second.memory_used(), 1, "the slot left is paid for");
    txn.merge_adj_add(b"b", 4);
    let grown = txn.merge_adj_ops.capacity() * ADJ;
    assert_eq!(second.memory_used(), grown as u64 + 2);
    // The one node of the map has places left.
    txn.push_node_delta(vec![b'm'], vec![3]).unwrap();
    assert_eq!(second.memory_used(), (grown + 2 + small_delta()) as u64);
    for at in 4..40 {
        txn.push_node_delta(vec![b'm'], vec![at]).unwrap();
    }
    let nodes = delta_nodes(3, 37);
    assert!(nodes > 0, "forty deltas take more than one node");
    let held = grown + 2 + nodes + 37 * small_delta();
    assert_eq!(second.memory_used(), held as u64);

    // The first statement's operands go without a credit, its own with one.
    txn.drop_node_deltas(b"n");
    txn.drop_adj_merges(b"a");
    assert_eq!(second.memory_used(), held as u64);
    txn.drop_node_deltas(b"m");
    txn.drop_adj_merges(b"b");
    assert_eq!(second.memory_used(), (grown + nodes) as u64);
    assert_eq!(first.memory_used(), paid_first);
}

/// A budget with room for the operand but not for the list or the map node
/// it needs refuses it before that is made. Bug prevented: the operand's own
/// slot was asked for alone, and the list of several was made.
#[test]
fn an_operand_is_refused_when_what_it_lies_in_does_not_fit() {
    let store = open();
    let stage = |delta: bool, limit: usize| {
        let mut txn = store.begin();
        txn.note_node_basis(b"n", Some(&[])).unwrap();
        let budget = charge(&mut txn, limit);
        if delta {
            txn.push_node_delta(vec![b'n'], vec![1]).unwrap();
        } else {
            txn.merge_adj_add(b"a", 1);
        }
        let staged = txn.merge_adj_ops.capacity() + txn.node_deltas().len();
        (txn.budget_refusal(), staged, budget.memory_used())
    };
    for (delta, one, whole, staged) in [
        (true, small_delta(), delta_nodes(0, 1) + small_delta(), 1),
        (false, ADJ + 1, 4 * ADJ + 1, 4),
    ] {
        for limit in [one, whole - 1] {
            let (refused, staged, used) = stage(delta, limit);
            assert!(
                matches!(refused, Some(BudgetStop::Memory { .. })),
                "{limit}: {refused:?}"
            );
            assert_eq!((staged, used), (0, 0), "{limit}");
        }
        assert_eq!(stage(delta, whole), (None, staged, whole as u64));
    }
}

/// An operand past a full list is refused the same way, and the list stays
/// as it was, paid for.
#[test]
fn a_full_list_without_room_to_grow_stays_as_it_is() {
    let store = open();
    let mut txn = store.begin();
    let full = 4 * (ADJ + 1);
    // Room for the fifth operand's own slot and for more, not for eight.
    let budget = charge(&mut txn, full + 8 * ADJ);
    for at in 0..4 {
        txn.merge_adj_add(b"a", at);
    }
    assert_eq!(budget.memory_used(), full as u64);
    txn.merge_adj_add(b"a", 4);
    assert!(matches!(
        txn.budget_refusal(),
        Some(BudgetStop::Memory { .. })
    ));
    assert_eq!(txn.merge_adj_ops.len(), 4);
    assert_eq!(txn.merge_adj_ops.capacity(), 4);
    assert_eq!(budget.memory_used(), full as u64);
}

/// Telling a statement's writes from those of the one before takes a set of
/// their keys, paid for from its first key through every growth. Bug
/// prevented: each key paid a share of the set, less than the set takes when
/// it is made.
#[test]
fn the_keys_a_statement_rewrote_are_paid_for_as_they_are_held() {
    let store = open();
    let mut txn = store.begin();
    charge(&mut txn, 1 << 20);
    txn.put(Partition::Schema, b"earlier", b"1").unwrap();
    let mut txn = store.resumed(txn);
    let budget = charge(&mut txn, 1 << 20);
    // The set holds the keys, a table of theirs at most seven eighths full,
    // and the list naming the table.
    let least = |keys: usize| {
        let slots = (keys * 8).div_ceil(7).next_power_of_two().max(4);
        // The node the first statement made has a place for ten of them.
        let nodes = (keys.max(10) - 10) * core::mem::size_of::<(StagedKey, Option<Vec<u8>>)>();
        nodes + keys * 2 + slots * (core::mem::size_of::<Vec<u8>>() + 1) + keys * 2 + 64
    };
    for at in 0..=200_u8 {
        txn.put(Partition::Schema, &[b'k', at], b"").unwrap();
        let used = budget.memory_used();
        let keys = usize::from(at) + 1;
        assert!(used >= least(keys) as u64, "{keys} keys, {used} bytes");
    }
    // Rewriting them takes nothing more.
    let used = budget.memory_used();
    for at in 0..=200_u8 {
        txn.put(Partition::Schema, &[b'k', at], b"").unwrap();
    }
    assert_eq!(budget.memory_used(), used);
}

/// A write whose value could not be made is not staged and costs nothing:
/// what was reserved for it is room for another operator, and the write made
/// before it stays, paid for by whoever paid. Bug prevented: the reservation
/// of the value never made was held until the statement ended.
#[test]
fn a_value_that_fails_to_encode_gives_its_payment_back() {
    const LEN: usize = 1 << 16;
    let failed = || StorageError::Serialization("the value has no encoding".into());
    let refused = |result: Result<(), StorageError>| {
        assert!(
            matches!(&result, Err(StorageError::Serialization(told)) if told.contains("no encoding")),
            "{result:?}"
        );
    };
    let store = open();
    let mut txn = store.begin();
    let first = charge(&mut txn, 2 * LEN);
    let fail_both = |txn: &mut Transaction<'_>, budget: &QueryBudget| {
        let used = budget.memory_used();
        refused(txn.put_encoded(Partition::Schema, b"key", LEN, |_| Err(failed())));
        assert_eq!(budget.memory_used(), used, "a write");
        refused(txn.put_stamped_encoded(Partition::NodeHistory, b"h", LEN, |_| Err(failed())));
        assert_eq!(budget.memory_used(), used, "a stamped record");
        assert_eq!(
            txn.buffered(Partition::Schema, b"key"),
            Some(&Some(b"old".to_vec()))
        );
        let stamped: Vec<_> = txn.staged_stamped(Partition::NodeHistory, b"h").collect();
        assert_eq!(stamped, [(&b"h"[..], &b"old"[..])]);
        let room = budget.reserve(budget.memory_limit() - used);
        assert!(room.is_ok(), "another operator has the room");
        assert_eq!(txn.budget_refusal(), None);
    };
    txn.put(Partition::Schema, b"key", b"old").unwrap();
    txn.put_stamped(Partition::NodeHistory, b"h", b"old")
        .unwrap();
    fail_both(&mut txn, &first);

    // The same writes were an earlier statement's: nothing of telling them
    // apart stays charged either, and the next write of the key replaces them.
    let mut txn = store.resumed(txn);
    let second = charge(&mut txn, 2 * LEN);
    fail_both(&mut txn, &second);
    assert_eq!(second.memory_used(), 0);
    txn.put(Partition::Schema, b"key", b"new").unwrap();
    assert_eq!(
        txn.buffered(Partition::Schema, b"key"),
        Some(&Some(b"new".to_vec()))
    );
}

/// The least budget `write` fits in on a fresh transaction, and what it holds
/// then. Every smaller one refuses it, staging nothing and holding nothing.
fn least_room(store: &Store, write: impl Fn(&mut Transaction<'_>)) -> usize {
    let staged = |limit: usize| {
        let mut txn = store.begin();
        let budget = charge(&mut txn, limit);
        write(&mut txn);
        let empty = txn.write_buffer.is_empty()
            && txn.stamped.is_empty()
            && txn.merge_counter_deltas.capacity() == 0
            && txn.post_state_checks.capacity() == 0
            && txn.effects.nodes.is_empty()
            && txn.effects.removed_edges.is_empty()
            && txn.effects.implications.is_empty();
        (txn.budget_refusal(), empty, budget.memory_used())
    };
    let (_, _, whole) = staged(1 << 20);
    let whole = whole as usize;
    assert_eq!(staged(whole), (None, false, whole as u64));
    for limit in [0, 1, whole / 2, whole - 1] {
        let (refused, empty, used) = staged(limit);
        assert!(
            matches!(refused, Some(BudgetStop::Memory { .. })),
            "{limit} of {whole}: {refused:?}"
        );
        assert_eq!((empty, used), (true, 0), "{limit} of {whole}");
    }
    whole
}

/// The first entry of every collection a write is staged in is refused by a
/// budget with room for the entry and not for the node, table or list made to
/// hold it. Bug prevented: an empty value under a key of one byte was staged
/// in a budget of an entry and a byte, while the map made a node of eleven.
#[test]
fn a_first_entry_is_refused_when_its_collection_does_not_fit() {
    use coordinode_core::schema::label_id::LabelId;
    let store = open();
    let label = LabelId::new(3).unwrap();
    let write = core::mem::size_of::<(StagedKey, Option<Vec<u8>>)>();
    let stamped = core::mem::size_of::<(StagedKey, Vec<u8>)>();
    let of = |write: &dyn Fn(&mut Transaction<'_>)| least_room(&store, write);
    let ignore = |refused: StorageResult<()>| {
        if let Err(e) = refused {
            assert!(matches!(e, StorageError::Budget(_)), "{e:?}");
        }
    };
    assert!(of(&|txn| ignore(txn.put(Partition::Schema, b"k", b""))) >= 11 * write);
    assert!(of(&|txn| ignore(txn.delete(Partition::Schema, b"k"))) >= 11 * write);
    assert!(of(&|txn| ignore(txn.put_stamped(Partition::NodeHistory, b"k", b""))) >= 11 * stamped);
    let counter = core::mem::size_of::<(Vec<u8>, i64)>();
    assert!(of(&|txn| txn.push_counter_delta(b"k", 1)) > 4 * counter);
    let key = core::mem::size_of::<Vec<u8>>();
    assert!(of(&|txn| txn.note_post_state_check(b"k")) > 4 * key);
    assert!(of(&|txn| ignore(txn.note_node_basis(b"k", Some(&[label])))) > 22 * key);
    assert!(of(&|txn| txn.note_removed_edge(b"k")) > 11 * key);
    assert!(of(&|txn| txn.note_implication(label, &[])) > 11 * key);
}

/// A key past a full node, and a counter past a full table, are refused by a
/// budget with room for the entry alone, and what was staged stays; a key
/// held already is written again in the same room.
#[test]
fn an_entry_is_refused_when_its_collection_cannot_grow() {
    let store = open();
    // Fills the first node, and the table through its first growth.
    let fill = |txn: &mut Transaction<'_>| {
        for at in 0..11_u8 {
            txn.put(Partition::Schema, &[at], b"").unwrap();
        }
        for at in 0..7_u8 {
            txn.push_counter_delta(&[at], 1);
        }
    };
    let mut txn = store.begin();
    let budget = charge(&mut txn, 1 << 20);
    fill(&mut txn);
    assert_eq!(txn.merge_counter_deltas.capacity(), 7);
    // The table it grew out of was held beside it, and is given back.
    let table = |slots| coordinode_core::budget::table_bytes::<(Vec<u8>, i64)>(slots);
    let nodes = TreeRoom::default().growth::<StagedKey, Option<Vec<u8>>>(0) as u64;
    let full = budget.memory_used();
    assert_eq!(full, nodes + 11 + table(7) + 7);
    assert!(budget.memory_peak() >= table(3) + table(7));

    let filled = || {
        let mut txn = store.begin();
        // Entries of several times their size, and neither growth.
        let budget = charge(&mut txn, full as usize + 400);
        fill(&mut txn);
        assert_eq!(txn.budget_refusal(), None);
        (txn, budget)
    };
    let (mut txn, budget) = filled();
    txn.put(Partition::Schema, &[3], b"again").unwrap();
    assert_eq!(budget.memory_used(), full + 5);
    let refused = txn.put(Partition::Schema, &[11], b"");
    assert!(
        matches!(
            refused,
            Err(StorageError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    assert_eq!(txn.write_buffer.len(), 11);
    assert_eq!(budget.memory_used(), full + 5);

    let (mut txn, budget) = filled();
    txn.push_counter_delta(&[3], 1);
    assert_eq!(txn.pending_counter_delta(&[3]), 2);
    txn.push_counter_delta(&[7], 1);
    assert!(matches!(
        txn.budget_refusal(),
        Some(BudgetStop::Memory { .. })
    ));
    assert_eq!(txn.merge_counter_deltas.capacity(), 7);
    assert_eq!(budget.memory_used(), full);
}

/// Withdrawing every record leaves the map its topmost node, paid for still,
/// and filling it again takes nothing for nodes. Bug prevented: a withdrawn
/// record gave back its share of a node that stayed.
#[test]
fn a_map_withdrawn_whole_is_filled_again_for_nothing() {
    let store = open();
    let mut txn = store.begin();
    let budget = charge(&mut txn, 1 << 20);
    let fill = |txn: &mut Transaction<'_>| {
        for at in 0..100_u8 {
            txn.put_stamped(Partition::NodeHistory, &[at], b"value")
                .unwrap();
        }
        budget.memory_used()
    };
    let full = fill(&mut txn);
    for at in 0..100_u8 {
        assert!(txn.unstage_stamped(Partition::NodeHistory, &[at]));
    }
    let entry = (stamped_key(b"k") + b"value".len()) as u64;
    assert_eq!(budget.memory_used(), full - 100 * entry);
    assert_eq!(fill(&mut txn), full);
}

/// The definitions a statement read are paid for as its commit keeps them, by
/// name and with the room of their list, each once however often it is read;
/// without room for one the commit is refused, for it would not know what it
/// depends on. Bug prevented: the names were copied and the list grew unpaid.
#[test]
fn the_definitions_a_commit_depends_on_are_paid_for_once() {
    use coordinode_core::txn::invariant::Claim;
    const NAME: usize = 100;
    let name = |at: usize| format!("{at:0width$}", width = NAME);
    let store = open();
    let mut txn = store.begin();
    let budget = charge(&mut txn, 1 << 20);
    for at in 0..40 {
        txn.note_label_schema_read(&name(at), 1);
        let used = budget.memory_used();
        // The names, the list with its free places, and an index beside it.
        let held = (at + 1) * NAME + txn.schema_reads.len() * core::mem::size_of::<Claim>();
        assert!(used > held as u64, "{used} for {} definitions", at + 1);
        txn.note_label_schema_read(&name(at), 1);
        assert_eq!(budget.memory_used(), used, "read again");
        assert_eq!(txn.schema_reads.len(), at + 1);
    }
    // Another revision of it, or a candidate for it, is something else.
    txn.note_label_schema_read(&name(0), 2);
    txn.note_label_candidate_read(&name(0), 2);
    assert_eq!(txn.schema_reads.len(), 42);
    assert_eq!(txn.budget_refusal(), None);

    let mut txn = store.begin();
    let budget = charge(&mut txn, NAME);
    txn.note_label_schema_read(&name(0), 1);
    assert!(matches!(
        txn.budget_refusal(),
        Some(BudgetStop::Memory { .. })
    ));
    assert!(txn.schema_reads.is_empty(), "nothing is kept unpaid");
    assert_eq!(budget.memory_used(), 0);
}

/// A counter table made by an earlier statement gives the next one nothing
/// for its slots when it is replaced.
#[test]
fn a_counter_table_is_paid_for_by_the_statement_that_grew_it() {
    let store = open();
    let mut txn = store.begin();
    let first = charge(&mut txn, 1 << 20);
    for at in 0..3_u8 {
        txn.push_counter_delta(&[at], 1);
    }
    let paid_first = first.memory_used();
    let mut txn = store.resumed(txn);
    let second = charge(&mut txn, 1 << 20);
    txn.push_counter_delta(&[0], 1);
    assert_eq!(second.memory_used(), 0, "added to a counter held");
    txn.push_counter_delta(&[3], 1);
    let table = coordinode_core::budget::table_bytes::<(Vec<u8>, i64)>(7);
    assert_eq!(second.memory_used(), table + 1);
    assert_eq!(first.memory_used(), paid_first);
}

/// Deltas of nodes written whole are folded into the records in the order
/// they were staged, node by node, and the others stay. The records, before
/// and after, and the decoded deltas are paid for before they are made: a
/// budget with room for the writes and not for folding them refuses the
/// commit. Bug prevented: a large record was decoded and encoded again at the
/// commit beside everything the statement held, and nothing was asked.
#[test]
fn folding_deltas_into_written_nodes_is_paid_for() {
    use coordinode_core::graph::doc_delta::{DocDelta, PathTarget};
    use coordinode_core::graph::node::{NodeId, NodeRecord, encode_node_key};
    use coordinode_core::graph::types::Value;
    use coordinode_core::schema::label_id::LabelId;
    const LARGE: usize = 1 << 18;
    let store = open();
    let key = |id: u64| encode_node_key(0, NodeId::from_raw(id));
    let record = |text: &str| {
        let mut record = NodeRecord::with_labels(vec![LabelId::new(3).unwrap()]);
        record.set(1, Value::String(text.repeat(LARGE)));
        record
    };
    let set = |field: u32, value: i64| {
        DocDelta::SetProperty {
            target: PathTarget::PropField(field),
            key: None,
            value: Value::Int(value),
        }
        .encode()
        .unwrap()
    };
    let staged = |limit: usize| {
        let mut txn = store.begin();
        let budget = charge(&mut txn, limit);
        for (id, text) in [(1, "x"), (2, "y")] {
            let bytes = record(text).to_msgpack().unwrap();
            txn.put(Partition::Node, &key(id), &bytes).unwrap();
        }
        txn.put(Partition::Node, &key(4), b"").unwrap();
        txn.delete(Partition::Node, &key(4)).unwrap();
        // Interleaved, a node written elsewhere and a deleted one between.
        for (id, field, value) in [
            (1, 2, 10),
            (2, 2, 20),
            (3, 2, 30),
            (1, 2, 11),
            (4, 2, 40),
            (2, 3, 21),
        ] {
            txn.push_node_delta(key(id), set(field, value)).unwrap();
        }
        assert_eq!(txn.budget_refusal(), None);
        (txn, budget)
    };

    let (mut txn, budget) = staged(16 * LARGE);
    let before = budget.memory_used();
    txn.fold_node_deltas_into_writes().unwrap();
    let left: Vec<_> = txn
        .node_deltas()
        .iter()
        .map(|(at, _)| at.to_vec())
        .collect();
    assert_eq!(left, [key(3)]);
    let mut first = record("x");
    first.set(2, Value::Int(11));
    let mut second = record("y");
    second.set(2, Value::Int(20));
    second.set(3, Value::Int(21));
    for (id, folded) in [(1, first), (2, second)] {
        let bytes = txn.buffered(Partition::Node, &key(id)).cloned();
        assert_eq!(bytes, Some(Some(folded.to_msgpack().unwrap())), "node {id}");
    }
    assert_eq!(txn.buffered(Partition::Node, &key(4)), Some(&None));
    // The record decoded and its new bytes, beside all that is staged; the
    // bytes replaced are given back.
    assert!(budget.memory_peak() >= before + 2 * LARGE as u64);
    assert!(budget.memory_used() < before + 1024);

    let (mut txn, budget) = staged(before as usize + LARGE + LARGE / 2);
    let refused = txn.fold_node_deltas_into_writes();
    assert!(
        matches!(refused, Err(CommitError::Budget(BudgetStop::Memory { .. }))),
        "{refused:?}"
    );
    assert_eq!(
        budget.memory_used(),
        before,
        "what was made for it is freed"
    );

    // An operand of another kind is not folded silently.
    let (mut txn, _) = staged(16 * LARGE);
    txn.push_node_delta(key(1), vec![0xff, 1]).unwrap();
    let refused = txn.fold_node_deltas_into_writes();
    assert!(
        matches!(&refused, Err(CommitError::Serialization(told)) if told.contains("prefix")),
        "{refused:?}"
    );
}

/// A property of node `id` set to `value`, encoded, and the node's key.
fn property_set(id: u64, field: u32, value: i64) -> (Vec<u8>, Vec<u8>) {
    use coordinode_core::graph::doc_delta::{DocDelta, PathTarget};
    use coordinode_core::graph::node::{NodeId, encode_node_key};
    let delta = DocDelta::SetProperty {
        target: PathTarget::PropField(field),
        key: None,
        value: coordinode_core::graph::types::Value::Int(value),
    };
    (
        encode_node_key(0, NodeId::from_raw(id)),
        delta.encode().unwrap(),
    )
}

/// Folding many deltas of one node ends wherever the statement is stopped:
/// while they are looked up, decoded or applied, and the node's record is
/// then as it was staged. Bug prevented: a group counted its work once and
/// then ran through all of it twice, whatever became of the statement.
#[test]
fn folding_into_one_node_stops_at_any_point() {
    use coordinode_core::graph::node::NodeRecord;
    use coordinode_core::schema::label_id::LabelId;
    use std::sync::atomic::{AtomicU64, Ordering};
    // The time is how often it was asked for.
    static CHECKS: AtomicU64 = AtomicU64::new(0);
    fn clock() -> u64 {
        CHECKS.fetch_add(1, Ordering::Relaxed)
    }
    const DELTAS: u32 = 3000;
    let store = open();
    let (key, _) = property_set(1, 0, 0);
    let record = NodeRecord::with_labels(vec![LabelId::new(3).unwrap()])
        .to_msgpack()
        .unwrap();
    let fold = |deadline: u64| {
        let mut txn = store.begin();
        let budget = Arc::new(QueryBudget::new(1 << 30).with_deadline(deadline, clock));
        txn.charge_writes_to(Some(budget));
        txn.put(Partition::Node, &key, &record).unwrap();
        for field in 0..DELTAS {
            let (key, operand) = property_set(1, field, 1);
            txn.push_node_delta(key, operand).unwrap();
        }
        assert_eq!(txn.budget_refusal(), None);
        CHECKS.store(0, Ordering::Relaxed);
        let done = txn.fold_node_deltas_into_writes();
        let left = txn.buffered(Partition::Node, &key).cloned().flatten();
        (done, left.unwrap())
    };
    let (done, folded) = fold(u64::MAX);
    done.unwrap();
    let folded = NodeRecord::from_msgpack(&folded).unwrap();
    assert_eq!(folded.props.len(), DELTAS as usize);
    let checks = CHECKS.load(Ordering::Relaxed);
    // Two or more in each of the three passes over the deltas.
    assert!(checks >= 6, "{checks} checks");
    for deadline in 0..checks {
        let (stopped, left) = fold(deadline);
        assert!(
            matches!(stopped, Err(CommitError::Budget(BudgetStop::Deadline))),
            "at check {deadline}: {stopped:?}"
        );
        assert_eq!(left, record, "at check {deadline}");
    }
}

/// Deltas of nodes written nowhere whole are looked through under the
/// statement's budget too, and are not looked at when nothing is written
/// whole. Bug prevented: only deltas that were folded counted as work, so a
/// cancelled statement searched for all the others to the end.
#[test]
fn looking_for_deltas_to_fold_is_cancelled() {
    use coordinode_core::budget::CancelFlag;
    let store = open();
    let fold = |written: bool| {
        let mut txn = store.begin();
        let flag = CancelFlag::new();
        let budget = Arc::new(QueryBudget::new(1 << 30).with_cancel(flag.clone()));
        txn.charge_writes_to(Some(Arc::clone(&budget)));
        if written {
            let (key, _) = property_set(5000, 0, 0);
            txn.delete(Partition::Node, &key).unwrap();
        }
        for id in 0..3000 {
            let (key, operand) = property_set(id, 1, 1);
            txn.push_node_delta(key, operand).unwrap();
        }
        flag.cancel();
        let before = budget.work_done();
        let done = txn.fold_node_deltas_into_writes();
        (done, budget.work_done() - before, txn.node_deltas().len())
    };
    let (done, work, left) = fold(true);
    assert!(
        matches!(done, Err(CommitError::Budget(BudgetStop::Cancelled))),
        "{done:?}"
    );
    assert!(work < 3000, "{work} looked at after the cancellation");
    assert_eq!(left, 3000);
    let (done, work, left) = fold(false);
    done.unwrap();
    assert_eq!((work, left), (0, 3000));
}

/// The labels a node had are paid for before they are copied, whether the
/// writer has them at hand or the stored record tells them: a budget short of
/// a byte records nothing of the node. Bug prevented: the list was made first
/// and the budget asked for it afterwards.
#[test]
fn the_labels_a_node_had_are_paid_for_before_they_are_copied() {
    use coordinode_core::graph::node::{NodeId, NodeRecord, encode_node_key};
    use coordinode_core::schema::label_id::LabelId;
    let store = open();
    let labels: Vec<_> = (1..=1_000).map(|id| LabelId::new(id).unwrap()).collect();
    let key = encode_node_key(0, NodeId::from_raw(1));
    let record = NodeRecord::with_labels(labels.clone());
    let stored = record.to_msgpack().unwrap();
    store.engine.put(Partition::Node, &key, &stored).unwrap();
    let mut reader = store.begin();
    reader.note_node_basis(&key, None).unwrap();
    assert_eq!(reader.node_basis(&key), Some(&labels[..]), "read back");

    for at_hand in [Some(&labels[..]), None] {
        let least = least_room(&store, |txn| {
            if let Err(e) = txn.note_node_basis(&key, at_hand) {
                assert!(matches!(e, StorageError::Budget(_)), "{e:?}");
            }
        });
        assert!(least >= size_of_val(&labels[..]) + key.len(), "{least}");
    }
}
