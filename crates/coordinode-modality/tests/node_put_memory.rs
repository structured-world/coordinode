//! What staging a node really allocates, against what the statement is
//! charged at that very moment, and what applying a unit does beside what the
//! store keeps. A binary of its own, since it replaces the global allocator.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, QueryBudget};
use coordinode_core::graph::doc_delta::{DocDelta, PathTarget};
use coordinode_core::graph::edge::PostingList;
use coordinode_core::graph::node::{
    NodeId, NodeRecord, VersionBounds, encode_node_key, encode_temporal_node_key,
};
use coordinode_core::graph::node_history::HistoryLayout;
use coordinode_core::graph::types::Value;
use coordinode_core::schema::label_id::LabelId;
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_modality::{LocalNodeStore, NodeStore as _, StoreError, VersionState};
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::merge::apply_doc_deltas_charged;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::transaction::Transaction;
use coordinode_storage::error::StorageError;
use coordinode_test_fixtures::alloc_peak::held_against;

#[global_allocator]
static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
    tracking_allocator::Allocator::system();

/// What staging may hold beside its charge, whatever the node holds.
const FIXED: usize = 16 << 10;
const LARGE: usize = 1 << 20;

fn open(dir: &std::path::Path) -> (StorageEngine, Arc<TimestampOracle>) {
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_embedded(
        &StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            dir,
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]),
        Arc::clone(&oracle),
    )
    .unwrap();
    (engine, oracle)
}

/// A node of one large property, told apart by its first letter.
fn large(letter: &str) -> NodeRecord {
    let mut record = NodeRecord::with_labels(vec![LabelId::new(3).unwrap()]);
    record.set(1, Value::String(letter.repeat(LARGE)));
    record
}

/// What `stage` returns and the most it holds, what it leaves staged in the
/// transaction included, never past its charge on `budget` at any moment.
fn within<T>(budget: &Arc<QueryBudget>, stage: impl FnOnce() -> T) -> (T, usize) {
    let read = Arc::clone(budget);
    let (outcome, held) = held_against(Arc::new(move || read.memory_used()), stage);
    eprintln!("peak {}, over {:?}", held.whole, held.whole_over);
    if let Some((event, bytes, reserved)) = held.whole_over {
        assert!(
            bytes as u64 <= reserved + FIXED as u64,
            "{bytes} bytes held of {reserved} charged at event {event}"
        );
    }
    (outcome, held.whole)
}

fn assert_no_room(refused: &Result<(), StoreError>) {
    assert!(
        matches!(
            refused,
            Err(StoreError::Budget(BudgetStop::Memory { .. })
                | StoreError::Storage(StorageError::Budget(BudgetStop::Memory { .. })))
        ),
        "{refused:?}"
    );
}

/// A node is encoded once, for the transaction to keep, after that is paid
/// for. Bug prevented: the encoding was made and copied before the budget was
/// asked, so a refused write had taken twice the node already.
#[test]
fn a_node_is_paid_before_it_is_encoded() {
    let dir = tempfile::tempdir().unwrap();
    let (engine, oracle) = open(dir.path());
    let id = NodeId::from_raw(1);
    let record = large("x");
    let put = |limit: u64| {
        let budget = Arc::new(QueryBudget::new(limit));
        let at = oracle.next();
        let mut txn = Transaction::new(&engine, Some(&oracle), at, Some(at.as_raw()));
        txn.charge_writes_to(Some(Arc::clone(&budget)));
        let (outcome, held) = within(&budget, || LocalNodeStore.put(&mut txn, 0, id, &record));
        let staged = txn
            .buffered(Partition::Node, &encode_node_key(0, id))
            .cloned();
        (outcome, held, staged)
    };
    let (staged, held, bytes) = put(LARGE as u64 * 3 / 2);
    staged.unwrap();
    assert!(held > LARGE, "the allocator records {held} bytes");
    assert_eq!(bytes, Some(Some(record.to_msgpack().unwrap())));

    let (refused, held, bytes) = put(LARGE as u64 / 2);
    assert_no_room(&refused);
    assert!(held < FIXED, "{held} bytes held for a node refused");
    assert_eq!(bytes, None);
}

/// A version of a temporal node and its history are each paid for before they
/// are encoded, in every layout, and nothing else of the version's size is
/// made: neither when the first of them is refused, nor the second. What is
/// staged is what both say of the version. Bug prevented: the whole version
/// was copied, and its block of the history made, before the budget was asked.
#[test]
fn a_version_and_its_history_are_paid_before_they_are_encoded() {
    const FROM: i64 = 1_000;
    let dir = tempfile::tempdir().unwrap();
    let (engine, oracle) = open(dir.path());
    let id = NodeId::from_raw(1);
    let (first, second) = (large("x"), large("y"));
    let row = encode_temporal_node_key(0, id, FROM);
    for layout in [
        HistoryLayout::Time,
        HistoryLayout::Entity,
        HistoryLayout::Both,
    ] {
        eprintln!("{layout:?}");
        let begin = |limit: u64| {
            let budget = Arc::new(QueryBudget::new(limit));
            let at = oracle.next();
            let mut txn = Transaction::new(&engine, Some(&oracle), at, Some(at.as_raw()));
            txn.charge_writes_to(Some(Arc::clone(&budget)));
            (budget, txn)
        };
        let put = |txn: &mut Transaction, from, record| {
            let state = VersionState::new(record, VersionBounds::default());
            LocalNodeStore.put_temporal(txn, 0, id, from, state, layout)
        };

        // Room for neither, then for the history alone.
        for (limit, most) in [(LARGE / 2, FIXED), (LARGE * 3 / 2, LARGE + FIXED)] {
            let (budget, mut txn) = begin(limit as u64);
            let (refused, held) = within(&budget, || put(&mut txn, FROM, &first));
            assert_no_room(&refused);
            assert!(held < most, "{held} bytes held in a limit of {limit}");
            assert_eq!(txn.buffered(Partition::NodeHistory, &row), None);
        }

        let (budget, mut txn) = begin(LARGE as u64 * 5 / 2);
        let (staged, held) = within(&budget, || put(&mut txn, FROM, &first));
        staged.unwrap();
        assert!(held > 2 * LARGE, "the allocator records {held} bytes");
        let encoded = first.to_msgpack().unwrap();
        assert_eq!(
            txn.buffered(Partition::NodeHistory, &row),
            Some(&Some(encoded.clone()))
        );
        let in_history = |txn: &Transaction, encoded: &[u8]| {
            txn.staged_stamped(Partition::NodeHistory, &[])
                .filter(|(_, value)| value.windows(encoded.len()).any(|held| held == encoded))
                .count()
        };
        assert_eq!(in_history(&txn, &encoded), 1);

        // Another version of the node by the same statement: with blocks, the
        // state staged before it is read back to be written beside it.
        let (budget, mut txn) = begin(16 * LARGE as u64);
        let (staged, _) = within(&budget, || {
            put(&mut txn, FROM, &first)?;
            put(&mut txn, FROM + 1, &second)
        });
        staged.unwrap();
        assert_eq!(in_history(&txn, &encoded), 1);
        assert_eq!(in_history(&txn, &second.to_msgpack().unwrap()), 1);
    }
}

/// Many versions of one node by one statement take the room of what is staged
/// and of the blocks being rewritten, not of every rewriting before. Bug
/// prevented: each version's blocks were charged beside the ones they
/// replaced, so the charge grew with the square of the versions.
#[test]
fn many_versions_of_a_node_are_paid_for_as_they_are_held() {
    const VERSIONS: i64 = 48;
    const BODY: usize = 64 << 10;
    let dir = tempfile::tempdir().unwrap();
    let (engine, oracle) = open(dir.path());
    let id = NodeId::from_raw(1);
    let versions: Vec<NodeRecord> = ('a'..='z')
        .chain('A'..='V')
        .map(|letter| {
            let mut record = NodeRecord::with_labels(vec![LabelId::new(3).unwrap()]);
            record.set(1, Value::String(letter.to_string().repeat(BODY)));
            record
        })
        .collect();
    assert_eq!(versions.len(), VERSIONS as usize);
    // The rows, the blocks before and after, and the states read back.
    let budget = Arc::new(QueryBudget::new((VERSIONS as usize * BODY * 9 / 2) as u64));
    let at = oracle.next();
    let mut txn = Transaction::new(&engine, Some(&oracle), at, Some(at.as_raw()));
    txn.charge_writes_to(Some(Arc::clone(&budget)));
    let (staged, _) = within(&budget, || {
        (0..).zip(&versions).try_for_each(|(from, record)| {
            let state = VersionState::new(record, VersionBounds::default());
            LocalNodeStore.put_temporal(&mut txn, 0, id, from, state, HistoryLayout::Entity)
        })
    });
    staged.unwrap();
    for (from, record) in (0..).zip(&versions) {
        let key = encode_temporal_node_key(0, id, from);
        assert_eq!(
            txn.buffered(Partition::NodeHistory, &key),
            Some(&Some(record.to_msgpack().unwrap()))
        );
    }
}

/// The list a record's many properties are sorted in is paid for before it
/// is made, in every form a node is staged in, and the bytes are the canonical
/// ones; a record of a few properties is sorted in place and pays for its
/// bytes alone. Bug prevented: the length of the encoding was taken, sorting
/// the properties, before the budget was asked for anything.
#[test]
fn a_wide_node_is_sorted_within_its_payment() {
    const WIDE: u32 = 4096;
    let record = |fields: u32| {
        let mut record = NodeRecord::with_labels(vec![LabelId::new(3).unwrap()]);
        for field in 1..=fields {
            record.set(field, Value::Bool(field % 2 == 0));
        }
        record
    };
    let wide = record(WIDE);
    let dir = tempfile::tempdir().unwrap();
    let (engine, oracle) = open(dir.path());
    let id = NodeId::from_raw(1);
    let key = encode_node_key(0, id);
    let put = |limit: u64, record: &NodeRecord, layout: Option<HistoryLayout>| {
        let budget = Arc::new(QueryBudget::new(limit));
        let at = oracle.next();
        let mut txn = Transaction::new(&engine, Some(&oracle), at, Some(at.as_raw()));
        txn.charge_writes_to(Some(Arc::clone(&budget)));
        let (outcome, _) = within(&budget, || match layout {
            None => LocalNodeStore.put(&mut txn, 0, id, record),
            Some(layout) => {
                let state = VersionState::new(record, VersionBounds::default());
                LocalNodeStore.put_temporal(&mut txn, 0, id, 7, state, layout)
            }
        });
        let (part, key) = match layout {
            None => (Partition::Node, key.clone()),
            Some(_) => (Partition::NodeHistory, encode_temporal_node_key(0, id, 7)),
        };
        let staged = txn.buffered(part, &key).cloned();
        (outcome, staged, budget)
    };
    let list = u64::from(WIDE) * 16;
    for layout in [
        None,
        Some(HistoryLayout::Time),
        Some(HistoryLayout::Entity),
        Some(HistoryLayout::Both),
    ] {
        // Room for the encoding, not for the list.
        let (refused, staged, _) = put(list - 1, &wide, layout);
        assert_no_room(&refused);
        assert_eq!(staged, None, "{layout:?}");
        let (done, staged, budget) = put(1 << 30, &wide, layout);
        done.unwrap();
        assert_eq!(staged, Some(Some(wide.to_msgpack().unwrap())), "{layout:?}");
        assert!(budget.memory_peak() >= budget.memory_used() + list / 2);
    }
    let (done, _, budget) = put(1 << 30, &record(16), None);
    done.unwrap();
    assert_eq!(
        budget.memory_peak(),
        budget.memory_used(),
        "sorted in place"
    );
}

/// The maps and tables writes are staged in never hold more than is paid,
/// whatever order the keys come in, through withdrawing records and across
/// statements, each of which pays for its own part. Bug prevented: an entry
/// paid for itself, while the map allocates its nodes for eleven and the
/// table its slots by doubling.
#[test]
fn staged_collections_never_outgrow_their_payment() {
    const KEYS: u64 = 4000;
    // The probe of a search, and nothing that grows with the entries.
    const PROBE: u64 = 512;
    let dir = tempfile::tempdir().unwrap();
    let (engine, oracle) = open(dir.path());
    type Order = fn(u64) -> u64;
    let orders: [(&str, Order); 3] = [
        ("rising", |at| at),
        ("falling", |at| KEYS - at),
        // An odd multiplier visits every key once.
        ("scattered", |at| at.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
    ];
    for (order, key) in orders {
        let at = oracle.next();
        let mut txn = Transaction::new(&engine, Some(&oracle), at, Some(at.as_raw()));
        // The entries of the first statement are there before the second.
        for (statement, from, to) in [(1, 0, KEYS / 4), (2, KEYS / 4, KEYS)] {
            let budget = Arc::new(QueryBudget::new(1 << 30));
            txn.charge_writes_to(Some(Arc::clone(&budget)));
            let read = Arc::clone(&budget);
            let ((), held) = held_against(Arc::new(move || read.memory_used()), || {
                for at in from..to {
                    let key = key(at).to_be_bytes();
                    txn.put(Partition::Schema, &key, b"value").unwrap();
                    txn.put_stamped(Partition::NodeHistory, &key, b"value")
                        .unwrap();
                    if at % 3 == 0 {
                        assert!(txn.unstage_stamped(Partition::NodeHistory, &key));
                    }
                    txn.push_counter_delta(&key, 1);
                    txn.note_removed_edge(&key);
                    txn.note_post_state_check(&key);
                }
            });
            assert_eq!(txn.budget_refusal(), None);
            assert!(held.whole > 100 << 10, "{} held", held.whole);
            if let Some((event, bytes, paid)) = held.whole_over {
                assert!(
                    bytes as u64 <= paid + PROBE,
                    "{order}, statement {statement}: {bytes} held of {paid} paid at {event}"
                );
            }
        }
    }
}

/// The first undeclared property set by a path is refused before its name is
/// copied, and one that is there already is set without a copy of its name.
/// Bug prevented: a record without such properties was taken for one that
/// needs no room, and the name went into the document and the map unpaid.
#[test]
fn a_long_property_name_is_paid_before_it_is_copied() {
    let name = "n".repeat(LARGE);
    let by_path = [DocDelta::SetPath {
        target: PathTarget::Extra,
        path: vec![name.clone()],
        value: rmpv::Value::from(1),
    }];
    let label = || NodeRecord::with_labels(vec![LabelId::new(3).unwrap()]);
    let apply = |room: usize, mut record: NodeRecord, deltas: &[DocDelta]| {
        let held = record.held_bytes();
        let budget = Arc::new(QueryBudget::new(held + room as u64));
        within(&budget, || {
            let mut charge = budget.reserve(held).unwrap();
            let done = apply_doc_deltas_charged(&mut record, deltas, &mut charge);
            if done.is_ok() {
                assert_eq!(charge.bytes(), record.held_bytes());
            }
            // Dropped here, so all it was given is compared with what it paid.
            drop(record);
            done
        })
    };
    let (refused, held) = apply(LARGE / 2, label(), &by_path);
    assert!(
        matches!(refused, Err(BudgetStop::Memory { .. })),
        "{refused:?}"
    );
    assert!(held < FIXED, "{held} held of a name refused");
    apply(LARGE + FIXED, label(), &by_path).0.unwrap();

    let mut named = label();
    named.set_extra(name.as_str(), Value::Int(0));
    let again = [DocDelta::SetProperty {
        target: PathTarget::Extra,
        key: Some(name),
        value: Value::Int(1),
    }];
    let (done, held) = apply(FIXED, named, &again);
    done.unwrap();
    assert!(held < FIXED, "{held} held to set what is there");
}

/// Undeclared properties changed by path and whole in turn take the room of
/// what they change, however many deltas there are. Bug prevented: all of
/// them were copied for each turn and stayed paid for until the last delta,
/// so a record that never grew ran out of a budget it fits many times.
#[test]
fn changing_properties_by_path_and_whole_in_turn_takes_no_more_each_time() {
    let mut record = NodeRecord::with_labels(vec![LabelId::new(3).unwrap()]);
    record.set_extra("text", Value::String("t".repeat(LARGE)));
    let deltas: Vec<DocDelta> = (0..50)
        .flat_map(|at: i64| {
            [
                DocDelta::SetPath {
                    target: PathTarget::Extra,
                    path: vec!["path".into()],
                    value: rmpv::Value::from(at),
                },
                DocDelta::SetProperty {
                    target: PathTarget::Extra,
                    key: Some("whole".into()),
                    value: Value::Int(at),
                },
            ]
        })
        .collect();
    let held = record.held_bytes();
    let budget = Arc::new(QueryBudget::new(held + FIXED as u64));
    let (done, _) = within(&budget, || {
        let mut charge = budget.reserve(held).unwrap();
        let done = apply_doc_deltas_charged(&mut record, &deltas, &mut charge);
        if done.is_ok() {
            assert_eq!(charge.bytes(), record.held_bytes());
            assert_eq!(budget.memory_used(), charge.bytes());
            let extra = record.extra.take().unwrap();
            assert_eq!(extra.get("path"), Some(&Value::Int(49)));
            assert_eq!(extra.get("whole"), Some(&Value::Int(49)));
            assert_eq!(extra.len(), 3);
        }
        done
    });
    done.unwrap();
}

/// The table of a record's properties stays paid for while properties are
/// removed from it one by one and others come. Bug prevented: slots a removal
/// leaves of no use are not in the capacity of the table, which was taken for
/// one of half its size, and the other half was given back while it was held.
#[test]
fn a_table_properties_are_removed_from_stays_paid_for() {
    // What a table of 2048 slots has room for.
    const FULL: u32 = 1792;
    let set = |at: u32| DocDelta::SetProperty {
        target: PathTarget::PropField(at),
        key: None,
        value: Value::Int(1),
    };
    let remove = |at: u32| DocDelta::RemoveProperty {
        target: PathTarget::PropField(at),
        key: None,
    };
    let filled: Vec<DocDelta> = (0..FULL).map(set).collect();
    let removed: Vec<DocDelta> = (0..FULL - 8).map(remove).collect();
    let refilled: Vec<DocDelta> = (FULL..2 * FULL).map(set).collect();
    let budget = Arc::new(QueryBudget::new(1 << 30));
    let ((), held) = within(&budget, || {
        let mut record = NodeRecord::with_labels(Vec::new());
        let mut charge = budget.reserve(record.held_bytes()).unwrap();
        for deltas in [&filled, &removed, &refilled] {
            for delta in deltas {
                let delta = std::slice::from_ref(delta);
                apply_doc_deltas_charged(&mut record, delta, &mut charge).unwrap();
                // What is held is compared with the payment at an allocation.
                std::hint::black_box(Box::new(0_u8));
            }
        }
        assert_eq!(record.props.len(), FULL as usize + 8);
        drop(record);
    });
    assert!(held > 4 * FIXED, "{held} held");
}

/// A list and a map of a document keep the room they grew to when what they
/// grew for is removed again, and it stays paid for as long as the record
/// lives. Bug prevented: a document was taken to hold its entries alone, and
/// the room beside them was given back while it was held.
#[test]
fn room_a_document_grew_to_stays_paid_for() {
    const ENTRIES: u32 = 4096;
    let field = PathTarget::PropField(1);
    let list = || rmpv::Value::Array((0..ENTRIES).map(rmpv::Value::from).collect());
    let map = || {
        // A document does not tell the room of its strings: these have none.
        let name = |at: u32| at.to_string().into_boxed_str().into_string();
        let entries = (0..ENTRIES).map(|at| (name(at).into(), at.into()));
        rmpv::Value::Map(vec![("inner".into(), rmpv::Value::Map(entries.collect()))])
    };
    let pushed = |value: u32| (field.clone(), vec!["inner".to_owned()], value);
    let (target, path, value) = pushed(ENTRIES);
    let in_list = [
        DocDelta::ArrayPush {
            target: target.clone(),
            path: Vec::new(),
            value: value.into(),
        },
        DocDelta::ArrayPull {
            target: target.clone(),
            path: Vec::new(),
            value: value.into(),
        },
    ];
    let path = [path, vec!["one more".to_owned()]].concat();
    let in_map = [
        DocDelta::SetPath {
            target: target.clone(),
            path: path.clone(),
            value: value.into(),
        },
        DocDelta::DeletePath { target, path },
    ];
    let documents: [(&dyn Fn() -> rmpv::Value, &[DocDelta]); 2] =
        [(&list, &in_list), (&map, &in_map)];
    for (document, deltas) in documents {
        let budget = Arc::new(QueryBudget::new(1 << 30));
        let read = Arc::clone(&budget);
        let ((record, charge), held) = held_against(Arc::new(move || read.memory_used()), || {
            let mut record = NodeRecord::with_labels(Vec::new());
            record.set(1, Value::Document(document()));
            let mut charge = budget.reserve(record.held_bytes()).unwrap();
            apply_doc_deltas_charged(&mut record, deltas, &mut charge).unwrap();
            (record, charge)
        });
        let slots = 2 * ENTRIES as usize * size_of::<rmpv::Value>();
        assert!(held.kept > slots, "{} kept", held.kept);
        assert!(
            held.kept as u64 <= charge.bytes(),
            "{} kept of {} paid",
            held.kept,
            charge.bytes()
        );
        assert_eq!(charge.bytes(), record.held_bytes());
    }
}

/// What decoding a document takes at any moment, and what it then holds, are
/// within the bound told from its bytes. Bug prevented: a list of one entry
/// takes room for four, and a longer one is beside the one it grew from while
/// it moves; neither was counted.
#[test]
fn a_document_is_decoded_within_its_bound() {
    for entries in [
        0_u32, 1, 2, 3, 4, 5, 8, 9, 17, 1000, 1025, 21_845, 21_846, 30_000, 32_768, 43_690, 43_691,
        70_000,
    ] {
        let list = rmpv::Value::Array((0..entries).map(rmpv::Value::from).collect());
        let pairs = (0..entries).map(|at| (at.to_string().into(), at.into()));
        let map = rmpv::Value::Map(pairs.collect());
        let nested = rmpv::Value::Array(vec![rmpv::Value::Array(vec![1.into()]); 3]);
        let typed = Value::Array(vec![Value::Int(1); entries as usize]);
        for value in [
            Value::Document(list),
            Value::Document(map),
            Value::Document(nested),
            typed,
        ] {
            let mut record = NodeRecord::with_labels(Vec::new());
            record.set(1, value);
            let bytes = record.to_msgpack().unwrap();
            let bound = NodeRecord::decode_bound(&bytes).unwrap();
            let (holds, held) = held_against(Arc::new(|| 0), || {
                let decoded = NodeRecord::from_msgpack(&bytes).unwrap();
                decoded.held_bytes() as usize - size_of::<NodeRecord>()
            });
            let what = record.get(1).unwrap().type_name();
            assert!(
                held.transient <= bound,
                "{what} of {entries}: {} taken, {bound} told",
                held.transient
            );
            assert!(
                holds <= bound,
                "{what} of {entries}: {holds} held, {bound} told"
            );
        }
    }
}

/// Applying a unit holds nothing of the size of what it writes beside the
/// unit and what the store keeps, for values stored with their revision and
/// without one. Bug prevented: every key and value was copied into the batch,
/// and every stamped value once more before the store copied it.
#[test]
fn a_unit_is_applied_without_a_copy_of_what_it_writes() {
    use coordinode_core::txn::proposal::{Mutation, PartitionId, in_namespace};
    use coordinode_storage::engine::merge::encode_add_batch;

    let dir = tempfile::tempdir().unwrap();
    let (engine, oracle) = open(dir.path());
    let row = large("x").to_msgpack().unwrap();
    let ids: Vec<u64> = (0..LARGE as u64).map(|id| id * 1000).collect();
    let operand = encode_add_batch(&ids);
    assert!(operand.len() > LARGE, "{} bytes", operand.len());
    let unit = in_namespace(
        engine.namespace(),
        [
            Mutation::Put {
                partition: PartitionId::Node,
                key: encode_node_key(0, NodeId::from_raw(1)),
                value: row.clone(),
            },
            Mutation::Put {
                partition: PartitionId::Schema,
                key: b"schema:large".to_vec(),
                value: row.clone(),
            },
            Mutation::Merge {
                partition: PartitionId::Adj,
                key: b"adj:R:out:1".to_vec(),
                operand: operand.clone(),
            },
        ],
    );
    let at = oracle.next().as_raw();
    let (applied, held) = held_against(Arc::new(|| 0), || engine.apply_proposal_at(&unit, at));
    applied.unwrap();

    let read = |part, key: &[u8]| engine.get(part, key).unwrap().unwrap();
    assert_eq!(
        read(Partition::Node, &encode_node_key(0, NodeId::from_raw(1))),
        row
    );
    assert_eq!(read(Partition::Schema, b"schema:large"), row);
    let edges = PostingList::from_bytes(&read(Partition::Adj, b"adj:R:out:1")).unwrap();
    assert!(edges.as_slice() == ids, "the edges are not those merged");
    let written = 2 * row.len() + operand.len();
    assert!(
        held.kept > written,
        "the allocator records {} bytes kept of {written}",
        held.kept
    );
    assert!(
        held.transient < FIXED,
        "{} bytes held beside what the store keeps",
        held.transient
    );
}
