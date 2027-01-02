use std::sync::Arc;

use super::*;
use crate::{EdgeInstance, EdgeStore as _, LocalEdgeStore, LocalNodeStore, NodeStore as _};
use coordinode_core::budget::QueryBudget;
use coordinode_core::graph::doc_delta::{DocDelta, PathTarget};
use coordinode_core::graph::node::NodeId;
use coordinode_core::graph::types::Value;
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};

/// A transaction names the records it wrote, changed and removed, and no
/// other: not a neighbouring key, the same node of another shard, or the pair
/// the other way round. One that wrote nothing names none. Bug prevented: a reader beside the
/// transaction took a record for unchanged that it had changed.
#[test]
fn a_transaction_names_the_records_it_changed() {
    let fixture = coordinode_test_fixtures::engine_for_logic();
    let engine = Arc::clone(&fixture.engine);
    let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1));
    let mut txn = Transaction::begin(&engine, Some(&oracle), oracle.next());
    assert!(StagedRecords::of(&txn).is_none(), "nothing is written");

    let [merged, removed, other] = [7, 8, 9].map(NodeId::from_raw);
    let change = DocDelta::SetProperty {
        target: PathTarget::PropField(1),
        key: None,
        value: Value::Int(1),
    };
    LocalNodeStore
        .buffer_node_delta(&mut txn, 0, merged, change.encode().unwrap(), None)
        .unwrap();
    let budget = QueryBudget::new(u64::MAX);
    let mut held = budget.empty_charge();
    let mut node_key = NodeRecordKey::paid_by(&mut held).unwrap();
    let mut edge_keys = EdgeKeys::on(&budget);
    // A pending change alone is told, with no whole record written.
    let staged = StagedRecords::of(&txn).expect("a change is pending");
    node_key.set(0, merged);
    assert!(staged.has_node(&node_key));
    node_key.set(0, removed);
    assert!(!staged.has_node(&node_key));

    LocalNodeStore.delete(&mut txn, 0, removed).unwrap();
    let props = [(1, Value::Int(9))];
    LocalEdgeStore
        .put_props(
            &mut txn,
            "LINKS",
            merged,
            other,
            &EdgeInstance::Sole,
            &props,
        )
        .unwrap();
    let staged = StagedRecords::of(&txn).expect("it has written");
    for (shard, node, expected) in [
        (0, merged, true),
        (0, removed, true),
        (0, other, false),
        (1, merged, false),
    ] {
        node_key.set(shard, node);
        assert_eq!(staged.has_node(&node_key), expected, "{shard} {node:?}");
    }
    for (edge_type, src, tgt, expected) in [
        ("LINKS", merged, other, true),
        ("LINKS", other, merged, false),
        ("LINK", merged, other, false),
    ] {
        edge_keys.name_sole((edge_type, src, tgt)).unwrap();
        assert_eq!(staged.has_edge_props(&edge_keys), expected, "{edge_type}");
    }
}
