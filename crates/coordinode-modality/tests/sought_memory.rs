//! What a commit holds while it looks for a match written since the view of
//! its attempt, against what the statement is charged at that very moment. A
//! binary of its own, since it replaces the global allocator.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;
use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, QueryBudget};
use coordinode_core::graph::edge::{
    encode_adj_key_forward, encode_adj_key_reverse, encode_discriminated_edgeprop_key,
    encode_edge_props,
};
use coordinode_core::graph::node::{NodeId, NodeRecord, encode_node_key};
use coordinode_core::graph::types::Value;
use coordinode_core::schema::definition::{EdgeTypeSchema, PropertyDef, PropertyType};
use coordinode_core::txn::sought::{
    Crossing, SoughtHop, SoughtMatch, SoughtNode, SoughtPath, SoughtProperty, SoughtRelationship,
};
use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
use coordinode_storage::engine::claims::evaluate::sought::{UnseenMatch, committed_since};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::merge::encode_add;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::error::{StorageError, StorageResult};
use coordinode_test_fixtures::alloc_peak::held_against;

#[global_allocator]
static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
    tracking_allocator::Allocator::system();

/// What the search may hold beside its charge, whatever the values are.
const FIXED: usize = 16 << 10;
const LARGE: usize = 1 << 20;

fn write(engine: &StorageEngine, id: u64, value: Value) {
    let mut record = NodeRecord::with_labels(Vec::new());
    record.set_extra("v", value);
    engine
        .put(
            Partition::Node,
            &encode_node_key(0, NodeId::from_raw(id)),
            &record.to_msgpack().unwrap(),
        )
        .unwrap();
}

/// A node holding `value`.
fn holding(value: Value) -> SoughtNode {
    let wanted = SoughtProperty {
        name: "v".into(),
        field: None,
        value,
    };
    SoughtNode::new(Vec::new(), vec![wanted]).expect("a value a node can hold")
}

/// The answer to whether a node holding `wanted` was written since the start,
/// decided in `limit` bytes and never holding more than is paid for.
fn sought(engine: &StorageEngine, wanted: Value, limit: usize) -> StorageResult<Option<u64>> {
    matched_since(engine, SoughtMatch::Node(holding(wanted)), 0, limit)
}

/// The node whose write since `view` completes `pattern`, decided as in
/// [`sought`].
fn matched_since(
    engine: &StorageEngine,
    pattern: SoughtMatch,
    view: u64,
    limit: usize,
) -> StorageResult<Option<u64>> {
    let patterns = [pattern];
    let nothing_staged = BTreeMap::new();
    let budget = Arc::new(QueryBudget::new(limit as u64));
    let read = Arc::clone(&budget);
    let (found, held) = held_against(Arc::new(move || read.memory_used()), || {
        committed_since(engine, &patterns, view, &nothing_staged, Some(&budget))
    });
    if let Some((event, bytes, paid)) = held.over {
        assert!(
            bytes as u64 <= paid + FIXED as u64,
            "{bytes} bytes held of {paid} paid at event {event}: {:?}",
            held.over_live
        );
    }
    assert_eq!(budget.memory_used(), 0, "all of it is given back");
    Ok(found?.map(|UnseenMatch { node, .. }| node.as_raw()))
}

/// A large value where a short one is sought is read once and told from it as
/// it stands: a limit with room for one copy of it decides.
/// Bug prevented: the key a row is looked up by copied the value, outside the
/// limit, and went on holding the room of the largest one met.
#[test]
fn a_large_value_that_is_not_the_one_sought_is_not_copied() {
    let fx = coordinode_test_fixtures::engine_for_logic();
    let text = |len| Value::String("x".repeat(len));
    write(&fx.engine, 1, Value::Binary(vec![b'x'; LARGE]));
    write(&fx.engine, 2, text(LARGE));
    let room = LARGE * 3 / 2;
    for wanted in [text(5), Value::Binary(vec![b'x'; 5])] {
        assert_eq!(sought(&fx.engine, wanted, room).unwrap(), None);
    }

    let refused = sought(&fx.engine, text(5), LARGE / 2);
    assert!(
        matches!(
            refused,
            Err(StorageError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );

    // The one sought is still found among them, a large one too.
    write(&fx.engine, 3, text(5));
    assert_eq!(sought(&fx.engine, text(5), room).unwrap(), Some(3));
    assert_eq!(sought(&fx.engine, text(LARGE), room).unwrap(), Some(2));
}

/// Documents are compared where they are, alike or not: the fields of one in
/// another order take no copy of it. The limit has to cover the row read, and
/// without room for that it is a refusal, never an answer.
/// Bug prevented: a comparison of two alike was refused for copies nobody
/// makes.
#[test]
fn a_document_is_compared_without_a_copy_of_it() {
    let fx = coordinode_test_fixtures::engine_for_logic();
    let text = |len| ("text", rmpv::Value::from("x".repeat(len)));
    let kind = || ("kind", rmpv::Value::from(1));
    let document = |fields: [(&str, rmpv::Value); 2]| {
        let fields = fields.map(|(name, value)| (rmpv::Value::from(name), value));
        Value::Document(rmpv::Value::Map(fields.to_vec()))
    };
    write(&fx.engine, 1, document([text(LARGE), kind()]));
    let room = LARGE * 3 / 2;
    let short = document([text(5), kind()]);
    assert_eq!(sought(&fx.engine, short, room).unwrap(), None);

    // The same one, its fields in another order.
    let alike = || document([kind(), text(LARGE)]);
    assert_eq!(sought(&fx.engine, alike(), room).unwrap(), Some(1));
    let refused = sought(&fx.engine, alike(), LARGE / 2);
    assert!(
        matches!(
            refused,
            Err(StorageError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
}

/// The relationships a route crosses are told apart by what their keys end
/// with, and that is held no longer than it is paid for: when the route is
/// found with every step still on it, when it would only go back over the
/// relationship it came by, and when there is no room for the next step.
/// Bug prevented: a route found, or refused further on, left its steps behind,
/// and what paid for each went before it.
#[test]
fn what_a_route_crosses_is_freed_before_its_charge() {
    // Under the longest key the store takes.
    const IDENTITY: usize = 40_000;
    let fx = coordinode_test_fixtures::engine_unflushed();
    let engine = &fx.engine;
    let mut schema = EdgeTypeSchema::new("R");
    schema.add_property(PropertyDef::new("source", PropertyType::Binary).not_null());
    schema.resolve_identity(Some("source")).unwrap();
    LocalSchemaStore::new(engine)
        .save_edge_type(&schema)
        .unwrap();
    for id in 2..=3 {
        write(engine, id, Value::Int(id as i64));
    }
    for (source, target) in [(1, 2), (2, 3)] {
        let ends = [source, target].map(NodeId::from_raw);
        let lists = [
            (encode_adj_key_forward("R", ends[0]), target),
            (encode_adj_key_reverse("R", ends[1]), source),
        ];
        for (key, member) in lists {
            engine
                .merge(Partition::Adj, &key, &encode_add(member))
                .unwrap();
        }
        let identity = Value::Binary(vec![source as u8; IDENTITY]);
        let key = encode_discriminated_edgeprop_key("R", ends[0], ends[1], &identity).unwrap();
        engine
            .put(Partition::EdgeProp, &key, &encode_edge_props(&[]).unwrap())
            .unwrap();
    }
    // The start alone is written since, so the way is walked from it.
    let view = engine.snapshot();
    write(engine, 1, Value::Int(1));

    let to = |crossing: Crossing, last: i64| {
        let hop = |end| SoughtHop {
            relationship: SoughtRelationship::new(
                vec!["R".into()],
                crossing,
                Vec::new(),
                Vec::new(),
            )
            .unwrap(),
            length: 1..=1,
            end: holding(Value::Int(end)),
        };
        SoughtMatch::Path(SoughtPath {
            shard_id: 0,
            start: holding(Value::Int(1)),
            hops: vec![hop(2), hop(last)],
            conditions: Vec::new(),
        })
    };
    let ample = 1 << 30;
    let on = to(Crossing::Along, 3);
    assert_eq!(
        matched_since(engine, on.clone(), view, ample).unwrap(),
        Some(1)
    );
    // The one relationship back to the start is the one it came by.
    let back = to(Crossing::Either, 1);
    assert_eq!(matched_since(engine, back, view, ample).unwrap(), None);

    // Room for one of the two steps.
    let refused = matched_since(engine, on, view, IDENTITY * 3 / 2);
    let Err(StorageError::Budget(BudgetStop::Memory {
        requested, used, ..
    })) = refused
    else {
        panic!("{refused:?}");
    };
    assert!(
        requested >= IDENTITY as u64 && used >= IDENTITY as u64,
        "{requested} bytes refused beside {used}: not the second step"
    );
}

/// A list sought where a document is stored is taken as one, and a vector in
/// it takes a whole value for each of its numbers there: that is paid for
/// before it is made, or refused.
/// Bug prevented: it was paid for by the size of the vector.
#[test]
fn a_list_taken_as_a_document_is_paid_for_as_one() {
    const NUMBERS: usize = LARGE / 32;
    let fx = coordinode_test_fixtures::engine_for_logic();
    let list = || Value::Array(vec![Value::Vector(vec![0.5; NUMBERS])]);
    let stored = Value::Document(list().to_rmpv());
    let decoded = list().rmpv_bytes() as usize;
    write(&fx.engine, 1, stored);
    // The row read, and the list as a document beside it.
    let room = 3 * decoded;
    assert_eq!(sought(&fx.engine, list(), room).unwrap(), Some(1));
    let refused = sought(&fx.engine, list(), decoded * 3 / 2);
    assert!(
        matches!(
            refused,
            Err(StorageError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
}
