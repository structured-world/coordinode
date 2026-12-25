use std::collections::BTreeMap;

use coordinode_core::graph::intern::{encode_field_id, field_id_key, field_name_key};
use coordinode_core::index::encoding::{encode_entry_key, encode_tuple};
use coordinode_core::index::identity::GenerationId;
use tempfile::TempDir;

use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::test_labels::bind;

const DEFINITION: &[u8] = b"schema:idx:00000001";

fn engine() -> (StorageEngine, TempDir) {
    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    (StorageEngine::open(&config).expect("open"), dir)
}

fn text(value: &str) -> Value {
    Value::String(value.to_owned())
}

/// The pattern of `labels` with `properties`, none of whose ids is known.
fn pattern(labels: &[&str], properties: &[(&str, Value)]) -> SoughtNode {
    SoughtNode::new(
        labels.iter().map(|l| (*l).to_owned()).collect(),
        properties
            .iter()
            .map(|(name, value)| SoughtProperty {
                name: (*name).to_owned(),
                field: None,
                value: value.clone(),
            })
            .collect(),
    )
    .expect("a pattern a node can match")
}

/// Write node `id` of `labels` with `properties` kept by name.
fn write(engine: &StorageEngine, id: u64, labels: &[&str], properties: &[(&str, Value)]) {
    let labels = labels.iter().map(|name| bind(engine, name)).collect();
    let mut record = NodeRecord::with_labels(labels);
    for (name, value) in properties {
        record.set_extra(*name, value.clone());
    }
    put(engine, id, &record);
}

fn put(engine: &StorageEngine, id: u64, record: &NodeRecord) {
    engine
        .put(
            Partition::Node,
            &encode_node_key(0, NodeId::from_raw(id)),
            &record.to_msgpack().expect("encode"),
        )
        .expect("node");
}

/// The id of the node of `sought` committed since `view`.
fn unseen(engine: &StorageEngine, sought: &[SoughtNode], view: lsm_tree::SeqNo) -> Option<u64> {
    committed_since(engine, sought, (view, view), &BTreeMap::new())
        .expect("decide")
        .map(|unseen| unseen.node.as_raw())
}

/// `pattern` answered by the index over its one property.
fn indexed(pattern: SoughtNode) -> SoughtNode {
    let tuple = encode_tuple(std::slice::from_ref(&pattern.properties()[0].value)).expect("tuple");
    pattern.found_by(SoughtEntries {
        shard_id: 0,
        generations: vec![GenerationId::from_raw(1)],
        tuple,
        definition: DEFINITION.to_vec(),
    })
}

/// The index entry of node `id` for `value`.
fn index(engine: &StorageEngine, id: u64, value: &Value) {
    let tuple = encode_tuple(std::slice::from_ref(value)).expect("tuple");
    engine
        .put(
            Partition::Idx,
            &encode_entry_key(GenerationId::from_raw(1), &tuple, id),
            &[],
        )
        .expect("entry");
}

/// Only a node of the pattern written since the view refuses: one the view
/// held was judged by the lookup, and one that differs in a value, lacks a
/// property or carries another label is no node of the pattern.
#[test]
fn only_a_node_of_the_pattern_written_since_is_unseen() {
    let (engine, _dir) = engine();
    let sought = [pattern(
        &["User"],
        &[("email", text("a")), ("n", Value::Int(1))],
    )];
    let all = [("email", text("a")), ("n", Value::Int(1))];
    write(&engine, 1, &["User"], &all);
    let view = engine.snapshot();
    assert_eq!(unseen(&engine, &sought, view), None, "held by the view");

    write(
        &engine,
        2,
        &["User"],
        &[("email", text("b")), ("n", Value::Int(1))],
    );
    write(&engine, 3, &["User"], &[("email", text("a"))]);
    write(&engine, 4, &["Group"], &all);
    write(
        &engine,
        5,
        &["User"],
        &[("email", text("a")), ("n", Value::Float(1.0))],
    );
    assert_eq!(
        unseen(&engine, &sought, view),
        None,
        "none is of the pattern"
    );

    write(&engine, 6, &["User"], &all);
    assert_eq!(unseen(&engine, &sought, view), Some(6));
}

/// Of several unseen nodes the latest is named, with the commit that wrote
/// it: a view holding that commit holds them all.
#[test]
fn the_latest_unseen_commit_is_named() {
    let (engine, _dir) = engine();
    let view = engine.snapshot();
    write(&engine, 7, &["User"], &[("email", text("a"))]);
    write(&engine, 3, &["User"], &[("email", text("b"))]);
    let sought = [
        pattern(&["User"], &[("email", text("a"))]),
        pattern(&["User"], &[("email", text("b"))]),
    ];
    let found = committed_since(&engine, &sought, (view, view), &BTreeMap::new())
        .expect("decide")
        .expect("both are unseen");
    assert_eq!(found.node, NodeId::from_raw(3));
    let after = engine.snapshot();
    assert!(found.commit_ts >= view && found.commit_ts < after);
    assert_eq!(unseen(&engine, &sought, found.commit_ts + 1), None);
}

/// At an end of a path a node that was one of the pattern in the view tells
/// nothing by being written again, whether an index answers or not. One that
/// became one of the pattern since does, and so does one written by a commit
/// the view may have missed.
#[test]
fn a_node_seen_at_an_end_of_a_path_is_not_unseen() {
    let (engine, _dir) = engine();
    let end = || pattern(&["User"], &[("email", text("a"))]).at_end_of_path();
    let both = [end(), indexed(end())];
    let before = engine.snapshot();
    index(&engine, 1, &text("a"));
    write(&engine, 1, &["User"], &[("email", text("a"))]);
    write(&engine, 2, &["User"], &[("email", text("b"))]);
    let view = engine.snapshot();
    write(
        &engine,
        1,
        &["User"],
        &[("email", text("a")), ("n", Value::Int(1))],
    );
    for sought in &both {
        let sought = std::slice::from_ref(sought);
        assert_eq!(unseen(&engine, sought, view), None);
        let missed = committed_since(&engine, sought, (view, before), &BTreeMap::new())
            .expect("decide")
            .map(|unseen| unseen.node.as_raw());
        assert_eq!(missed, Some(1), "written by a commit the view may miss");
    }
    index(&engine, 2, &text("a"));
    write(&engine, 2, &["User"], &[("email", text("a"))]);
    for sought in &both {
        assert_eq!(unseen(&engine, std::slice::from_ref(sought), view), Some(2));
    }
}

/// A property the statement knew no id of, bound and written by the commit it
/// did not see, is read under that id.
#[test]
fn a_property_bound_since_the_view_is_read_under_its_id() {
    let (engine, _dir) = engine();
    let label = bind(&engine, "User");
    let view = engine.snapshot();
    let field = 9u32;
    engine
        .put(
            Partition::Schema,
            &field_name_key("email"),
            &encode_field_id(field),
        )
        .expect("name");
    engine
        .put(Partition::Schema, &field_id_key(field), b"email")
        .expect("id");
    let mut record = NodeRecord::new(label);
    record.set(field, text("a"));
    put(&engine, 1, &record);
    let sought = [pattern(&["User"], &[("email", text("a"))])];
    assert_eq!(unseen(&engine, &sought, view), Some(1));
}

/// A node deleted again since the view is not there to be found.
#[test]
fn a_node_written_and_deleted_since_is_absent() {
    let (engine, _dir) = engine();
    let view = engine.snapshot();
    write(&engine, 1, &["User"], &[("email", text("a"))]);
    engine
        .delete(Partition::Node, &encode_node_key(0, NodeId::from_raw(1)))
        .expect("delete");
    let sought = [pattern(&["User"], &[("email", text("a"))])];
    assert_eq!(unseen(&engine, &sought, view), None);
}

/// A lookup an index answered is decided from its entries: the entry of a
/// node written since names it, and one whose node no longer holds the value
/// names nothing.
#[test]
fn an_answering_index_names_the_unseen_node() {
    let (engine, _dir) = engine();
    let view = engine.snapshot();
    let sought = [indexed(pattern(&["User"], &[("email", text("a"))]))];
    index(&engine, 1, &text("a"));
    write(&engine, 1, &["User"], &[("email", text("b"))]);
    assert_eq!(unseen(&engine, &sought, view), None, "the value moved on");

    index(&engine, 2, &text("a"));
    write(&engine, 2, &["User"], &[("email", text("a"))]);
    assert_eq!(unseen(&engine, &sought, view), Some(2));
}

/// An index changed since the view proves no absence by its entries: the
/// node is found by its row.
#[test]
fn an_index_changed_since_the_view_is_not_believed() {
    let (engine, _dir) = engine();
    let view = engine.snapshot();
    write(&engine, 1, &["User"], &[("email", text("a"))]);
    let sought = [indexed(pattern(&["User"], &[("email", text("a"))]))];
    assert_eq!(
        unseen(&engine, &sought, view),
        None,
        "decided by its entries"
    );

    engine
        .put(Partition::Schema, DEFINITION, b"changed")
        .expect("definition");
    assert_eq!(unseen(&engine, &sought, view), Some(1));
}

/// A row that does not decode decides nothing: read as absent it would let a
/// second node of the pattern in.
#[test]
fn a_row_that_does_not_decode_is_an_error() {
    let (engine, _dir) = engine();
    let view = engine.snapshot();
    engine
        .put(
            Partition::Node,
            &encode_node_key(0, NodeId::from_raw(1)),
            &[0xC1],
        )
        .expect("bytes that are no node");
    let sought = [pattern(&["User"], &[("email", text("a"))])];
    assert!(committed_since(&engine, &sought, (view, view), &BTreeMap::new()).is_err());
}
