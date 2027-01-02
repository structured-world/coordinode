use std::collections::BTreeMap;
use std::ops::Bound;
use std::time::Duration;

use coordinode_core::budget::{BudgetStop, CancelFlag};
use coordinode_core::graph::edge::{
    encode_adj_key_forward, encode_adj_key_reverse, encode_discriminated_edgeprop_key,
    encode_edge_props, encode_edgeprop_key,
};
use coordinode_core::graph::intern::{encode_field_id, field_id_key, field_name_key};
use coordinode_core::index::encoding::{encode_entry_key, encode_tuple};
use coordinode_core::index::identity::GenerationId;
use coordinode_core::txn::sought::{
    Crossing, SoughtCondition, SoughtElement, SoughtHop, SoughtPart, SoughtPath, SoughtRelationship,
};
use coordinode_core::txn::timestamp::TimestampOracle;
use tempfile::TempDir;

use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::merge::{encode_add, encode_add_batch, encode_remove};
use crate::engine::test_labels::bind;
use crate::error::StorageError;

const DEFINITION: &[u8] = b"schema:idx:00000001";

fn config(dir: &TempDir) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

fn engine() -> (StorageEngine, TempDir) {
    let dir = TempDir::new().expect("tempdir");
    (StorageEngine::open(&config(&dir)).expect("open"), dir)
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

/// Bind `id` to the property `name`, both ways.
fn name_field(engine: &StorageEngine, id: u32, name: &str) {
    engine
        .put(
            Partition::Schema,
            &field_name_key(name),
            &encode_field_id(id),
        )
        .expect("name");
    engine
        .put(Partition::Schema, &field_id_key(id), name.as_bytes())
        .expect("id");
}

/// The match of the nodes `sought` committed since `view`.
fn found(
    engine: &StorageEngine,
    sought: &[SoughtNode],
    view: lsm_tree::SeqNo,
) -> StorageResult<Option<UnseenMatch>> {
    let sought: Vec<SoughtMatch> = sought.iter().cloned().map(SoughtMatch::Node).collect();
    committed_since(engine, &sought, view, &BTreeMap::new(), None)
}

/// The id of the node of `sought` committed since `view`.
fn unseen(engine: &StorageEngine, sought: &[SoughtNode], view: lsm_tree::SeqNo) -> Option<u64> {
    found(engine, sought, view)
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

/// Patterns each bound to a node of its own and alike in all else cost a row
/// of another node nothing: it is looked up among those of its own node. Ones
/// bound to none are judged one by one, and a cancelled statement ends among
/// them.
/// Bug prevented: every row was compared with the node of each pattern, and
/// none of that was counted, so a cancellation waited for all of it.
#[test]
fn a_row_is_not_judged_by_the_patterns_of_other_nodes() {
    const PATTERNS: u64 = 2 * coordinode_core::budget::CHECK_EVERY;
    const ROWS: u64 = 4;
    let (engine, _dir) = engine();
    let view = engine.snapshot();
    let all = [("email", text("a"))];
    for id in 1..=ROWS {
        write(&engine, PATTERNS + id, &["User"], &all);
    }
    let decide = |sought: &[SoughtMatch], budget: &QueryBudget| {
        committed_since(&engine, sought, view, &BTreeMap::new(), Some(budget))
            .map(|unseen| unseen.map(|unseen| unseen.node.as_raw()))
    };

    let bound = (1..=PATTERNS).map(|id| pattern(&["User"], &all).being(node(id)));
    let bound: Vec<SoughtMatch> = bound.map(SoughtMatch::Node).collect();
    let budget = QueryBudget::new(u64::MAX);
    assert_eq!(decide(&bound, &budget).expect("decide"), None);
    let work = budget.work_done();
    assert!(work < 2 * PATTERNS, "{work}: each pattern is met once");

    let of_none = vec![SoughtMatch::Node(pattern(&["Group"], &all)); PATTERNS as usize];
    let budget = QueryBudget::new(u64::MAX);
    assert_eq!(decide(&of_none, &budget).expect("decide"), None);
    let work = budget.work_done();
    assert!(work >= ROWS * PATTERNS, "{work}: each judged is counted");

    for sought in [&bound, &of_none] {
        let cancelled = QueryBudget::new(u64::MAX);
        cancelled.cancel();
        let stopped = decide(sought, &cancelled);
        assert!(
            matches!(stopped, Err(StorageError::Budget(BudgetStop::Cancelled))),
            "{stopped:?}"
        );
        assert_eq!(cancelled.memory_used(), 0, "given back");
    }

    // The node one of them is bound to is still found.
    write(&engine, 7, &["User"], &all);
    let budget = QueryBudget::new(u64::MAX);
    assert_eq!(decide(&bound, &budget).expect("decide"), Some(7));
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
    let found = found(&engine, &sought, view)
        .expect("decide")
        .expect("both are unseen");
    assert_eq!(found.node, NodeId::from_raw(3));
    let after = engine.snapshot();
    assert!(found.commit_ts >= view && found.commit_ts < after);
    assert_eq!(unseen(&engine, &sought, found.commit_ts + 1), None);
}

fn node(id: u64) -> NodeId {
    NodeId::from_raw(id)
}

/// Put `target` in the lists of the pair, both ways.
fn link(engine: &StorageEngine, edge_type: &str, source: u64, target: u64) {
    let (forward, reverse) = lists(edge_type, source, target);
    engine
        .merge(Partition::Adj, &forward, &encode_add(target))
        .expect("forward");
    engine
        .merge(Partition::Adj, &reverse, &encode_add(source))
        .expect("reverse");
}

fn lists(edge_type: &str, source: u64, target: u64) -> (Vec<u8>, Vec<u8>) {
    (
        encode_adj_key_forward(edge_type, node(source)),
        encode_adj_key_reverse(edge_type, node(target)),
    )
}

/// A relationship of `types`, any when there is none, holding `properties`,
/// whose ids are given.
fn related(
    types: &[&str],
    crossing: Crossing,
    properties: &[(&str, u32, Value)],
) -> SoughtRelationship {
    SoughtRelationship::new(
        types.iter().map(|t| (*t).to_owned()).collect(),
        crossing,
        properties
            .iter()
            .map(|(name, field, value)| SoughtProperty {
                name: (*name).to_owned(),
                field: Some(*field),
                value: value.clone(),
            })
            .collect(),
        Vec::new(),
    )
    .expect("a relationship there can be")
}

type Hop = (
    SoughtRelationship,
    core::ops::RangeInclusive<u32>,
    SoughtNode,
);

fn path(start: SoughtNode, hops: Vec<Hop>) -> SoughtMatch {
    path_where(start, hops, Vec::new())
}

fn path_where(start: SoughtNode, hops: Vec<Hop>, conditions: Vec<SoughtCondition>) -> SoughtMatch {
    SoughtMatch::Path(SoughtPath {
        shard_id: 0,
        start,
        hops: hops
            .into_iter()
            .map(|(relationship, length, end)| SoughtHop {
                relationship,
                length,
                end,
            })
            .collect(),
        conditions,
    })
}

/// `(:A)-[relationship]-(:B)`.
fn a_to_b(relationship: SoughtRelationship) -> SoughtMatch {
    path(
        pattern(&["A"], &[]),
        vec![(relationship, 1..=1, pattern(&["B"], &[]))],
    )
}

/// The id named for the path `sought`.
fn unseen_path(engine: &StorageEngine, sought: &SoughtMatch, view: lsm_tree::SeqNo) -> Option<u64> {
    let sought = std::slice::from_ref(sought);
    committed_since(engine, sought, view, &BTreeMap::new(), None)
        .expect("decide")
        .map(|unseen| unseen.node.as_raw())
}

/// Nodes 1 of `A` and 2 of `B`, and the view after them.
fn ends() -> (StorageEngine, TempDir, lsm_tree::SeqNo) {
    let (engine, dir) = engine();
    write(&engine, 1, &["A"], &[]);
    write(&engine, 2, &["B"], &[]);
    let view = engine.snapshot();
    (engine, dir, view)
}

/// A relationship alone completes a path between nodes that were there. One
/// of another type, the other way round or from another node does not, and
/// neither does writing an end of a path that is still not one.
#[test]
fn a_relationship_between_known_nodes_completes_a_path() {
    let (engine, _dir, view) = ends();
    write(&engine, 3, &["C"], &[]);
    let along = a_to_b(related(&["R"], Crossing::Along, &[]));
    let against = a_to_b(related(&["R"], Crossing::Against, &[]));
    let either = a_to_b(related(&["R"], Crossing::Either, &[]));
    let any = a_to_b(related(&[], Crossing::Along, &[]));

    write(&engine, 1, &["A"], &[("n", Value::Int(1))]);
    link(&engine, "S", 1, 2);
    link(&engine, "R", 2, 1);
    link(&engine, "R", 3, 2);
    assert_eq!(unseen_path(&engine, &along, view), None);
    assert_eq!(unseen_path(&engine, &against, view), Some(2));
    assert_eq!(unseen_path(&engine, &either, view), Some(2));

    let after = engine.snapshot();
    link(&engine, "R", 1, 2);
    assert_eq!(unseen_path(&engine, &along, view), Some(1));
    assert_eq!(unseen_path(&engine, &along, engine.snapshot()), None);
    engine
        .put(
            Partition::Schema,
            b"schema:edge_type:R:00000001",
            b"a revision",
        )
        .expect("the type is known");
    assert_eq!(unseen_path(&engine, &any, after), Some(1));
}

/// A path is completed as well by the node at one of its places, whichever
/// it is: the relationships were there and the node became one of the
/// pattern. A node that joins no such path completes none.
#[test]
fn a_node_completes_a_path_at_any_place() {
    let hop = || related(&["R"], Crossing::Along, &[]);
    let sought = path(
        pattern(&["A"], &[]),
        vec![
            (hop(), 1..=1, pattern(&["M"], &[("on", Value::Bool(true))])),
            (hop(), 1..=1, pattern(&["B"], &[])),
        ],
    );
    let on = [("on", Value::Bool(true))];
    type Written<'w> = (u64, &'w str, &'w [(&'w str, Value)]);
    let last: [Written<'_>; 3] = [(1, "A", &[]), (2, "M", &on), (3, "B", &[])];
    for (id, label, properties) in last {
        let (engine, _dir) = engine();
        for (other, label, properties) in last {
            if other == id {
                write(&engine, other, &["Unmade"], &[]);
            } else {
                write(&engine, other, &[label], properties);
            }
        }
        link(&engine, "R", 1, 2);
        link(&engine, "R", 2, 3);
        let view = engine.snapshot();
        write(&engine, 9, &[label], properties);
        assert_eq!(unseen_path(&engine, &sought, view), None, "place of {id}");
        write(&engine, id, &[label], properties);
        assert_eq!(
            unseen_path(&engine, &sought, view),
            Some(id),
            "place of {id}"
        );
    }
}

/// A walk of several relationships is completed by any of them, within its
/// bounds and not beyond, a cycle on the way included.
#[test]
fn a_relationship_completes_a_walk_within_its_bounds() {
    let walk = |length| {
        path(
            pattern(&["A"], &[]),
            vec![(
                related(&["R"], Crossing::Along, &[]),
                length,
                pattern(&["B"], &[]),
            )],
        )
    };
    for missing in [(1, 3), (3, 4), (4, 2)] {
        let (engine, _dir, _) = ends();
        write(&engine, 3, &["C"], &[]);
        write(&engine, 4, &["C"], &[]);
        link(&engine, "R", 3, 3);
        for (source, target) in [(1, 3), (3, 4), (4, 2)] {
            if (source, target) != missing {
                link(&engine, "R", source, target);
            }
        }
        let view = engine.snapshot();
        link(&engine, "R", missing.0, missing.1);
        assert_eq!(unseen_path(&engine, &walk(1..=2), view), None);
        assert_eq!(unseen_path(&engine, &walk(1..=3), view), Some(missing.0));
        assert_eq!(unseen_path(&engine, &walk(3..=3), view), Some(missing.0));
    }
}

/// `(:A)-[:R*length]-(:A)`, crossed either way.
fn a_to_a_within(length: core::ops::RangeInclusive<u32>) -> SoughtMatch {
    let r = related(&["R"], Crossing::Either, &[]);
    path(
        pattern(&["A"], &[]),
        vec![(r, length, pattern(&["A"], &[]))],
    )
}

/// A walk crosses no relationship twice: there and back over the only one
/// between two nodes is no walk of two, from the node written as from the
/// relationship. Over another relationship, or another one of the pair, it is.
#[test]
fn a_walk_does_not_return_over_the_relationship_it_came_by() {
    let two = a_to_a_within(2..=2);
    let (engine, _dir) = engine();
    write(&engine, 1, &["A"], &[]);
    write(&engine, 2, &["A"], &[]);
    let view = engine.snapshot();
    link(&engine, "R", 1, 2);
    assert_eq!(unseen_path(&engine, &two, view), None);
    write(&engine, 1, &["A"], &[("n", Value::Int(1))]);
    assert_eq!(unseen_path(&engine, &two, view), None, "from the node");
    assert_eq!(unseen_path(&engine, &a_to_a_within(1..=2), view), Some(1));

    let view = engine.snapshot();
    write(&engine, 3, &["A"], &[]);
    link(&engine, "R", 2, 3);
    assert_eq!(unseen_path(&engine, &two, view), Some(2));

    let view = engine.snapshot();
    link(&engine, "R", 2, 1);
    assert!(unseen_path(&engine, &two, view).is_some(), "the way back");
}

/// Relationships of one pair that their type tells apart are each crossed
/// once, so two of them lead there and back, and one with only versions of
/// itself does not.
#[test]
fn a_walk_returns_over_another_relationship_of_the_pair() {
    let two = a_to_a_within(2..=2);
    for (discriminated, temporal, found) in [(true, false, true), (false, true, false)] {
        let (engine, _dir) = engine();
        super::super::tests::define(&engine, "R", discriminated, temporal);
        write(&engine, 1, &["A"], &[]);
        write(&engine, 2, &["A"], &[]);
        let nothing = encode_edge_props(&[]).expect("encode");
        let instance = |at: i64| {
            let named = if temporal {
                Value::Timestamp(at)
            } else {
                text(&at.to_string())
            };
            let key = encode_discriminated_edgeprop_key("R", node(1), node(2), &named)
                .expect("a value that tells relationships apart");
            engine
                .put(Partition::EdgeProp, &key, &nothing)
                .expect("the instance");
        };
        let view = engine.snapshot();
        link(&engine, "R", 1, 2);
        instance(1);
        assert_eq!(unseen_path(&engine, &two, view), None, "one");
        link(&engine, "R", 1, 2);
        instance(2);
        assert_eq!(unseen_path(&engine, &two, view).is_some(), found, "two");
    }
}

/// What holds within one hop holds across the hops of a pattern: the
/// relationship one crossed is not crossed by another, whichever is of
/// several, and one of another type is no such relationship.
#[test]
fn a_path_crosses_no_relationship_in_two_hops() {
    let a = || pattern(&["A"], &[]);
    let either = |edge_type| related(&[edge_type], Crossing::Either, &[]);
    let two = path(
        a(),
        vec![(either("R"), 1..=1, a()), (either("R"), 1..=1, a())],
    );
    let walk_first = path(
        a(),
        vec![(either("R"), 1..=2, a()), (either("R"), 1..=1, a())],
    );
    let turned = path(
        a(),
        vec![
            (related(&["R"], Crossing::Along, &[]), 1..=1, a()),
            (related(&["R"], Crossing::Against, &[]), 1..=1, a()),
        ],
    );
    let any_then_r = path(
        a(),
        vec![
            (related(&[], Crossing::Either, &[]), 1..=1, a()),
            (either("R"), 1..=1, a()),
        ],
    );
    let of_two_types = path(
        a(),
        vec![(either("R"), 1..=1, a()), (either("S"), 1..=1, a())],
    );

    let (engine, _dir) = engine();
    super::super::tests::define(&engine, "R", false, false);
    super::super::tests::define(&engine, "S", false, false);
    write(&engine, 1, &["A"], &[]);
    write(&engine, 2, &["A"], &[]);
    let view = engine.snapshot();
    link(&engine, "R", 1, 2);
    write(&engine, 1, &["A"], &[("n", Value::Int(1))]);
    for sought in [&two, &walk_first, &turned, &any_then_r, &of_two_types] {
        assert_eq!(unseen_path(&engine, sought, view), None, "{sought:?}");
    }
    link(&engine, "S", 1, 2);
    for sought in [&any_then_r, &of_two_types] {
        assert!(unseen_path(&engine, sought, view).is_some(), "{sought:?}");
    }
    for sought in [&two, &walk_first, &turned] {
        assert_eq!(unseen_path(&engine, sought, view), None, "{sought:?}");
    }
    write(&engine, 3, &["A"], &[]);
    link(&engine, "R", 3, 2);
    for sought in [&two, &walk_first, &turned] {
        assert!(unseen_path(&engine, sought, view).is_some(), "{sought:?}");
    }
}

/// Two hops there and back over a pair with two relationships need one each:
/// when one relationship alone has what both ask for, there is no path.
#[test]
fn two_hops_need_a_relationship_each() {
    let of = |name: &str, field, value: &str| {
        related(&["R"], Crossing::Either, &[(name, field, text(value))])
    };
    let a = || pattern(&["A"], &[]);
    let there_and_back = |one, other| path(a(), vec![(one, 1..=1, a()), (other, 1..=1, a())]);
    let (engine, _dir) = engine();
    super::super::tests::define(&engine, "R", true, false);
    write(&engine, 1, &["A"], &[]);
    write(&engine, 2, &["A"], &[]);
    let view = engine.snapshot();
    link(&engine, "R", 1, 2);
    for (context, color) in [("x", "red"), ("y", "blue")] {
        let key = encode_discriminated_edgeprop_key("R", node(1), node(2), &text(context))
            .expect("a value that tells relationships apart");
        let record = encode_edge_props(&[(7, text(color))]).expect("encode");
        engine
            .put(Partition::EdgeProp, &key, &record)
            .expect("the instance");
    }
    let by_context = |value| of("context", 9, value);
    let by_color = |value| of("color", 7, value);
    let same = there_and_back(by_context("x"), by_color("red"));
    assert_eq!(unseen_path(&engine, &same, view), None);
    let apart = there_and_back(by_context("x"), by_color("blue"));
    assert!(unseen_path(&engine, &apart, view).is_some());
}

/// The condition that the property `name` of `on` equals `other` of the part
/// `of`; one that neither holds is equal.
fn equals(
    (on, name): (SoughtPart, &'static str),
    (of, other): (SoughtPart, &'static str),
) -> SoughtCondition {
    let reads: Vec<SoughtPart> = (of != on).then_some(of).into_iter().collect();
    let at = reads.len();
    SoughtCondition::new(on, reads, 0, move |candidate| {
        let value = |at: usize, name: &str| match candidate.elements[at]? {
            SoughtElement::Node { record, .. } => record.get_extra(name).cloned(),
            SoughtElement::Relationship(crossed) => {
                crossed.stored.last().map(|(_, value)| value.clone())
            }
        };
        Ok(value(0, name) == value(at, other))
    })
}

fn of_node(place: usize, name: &'static str) -> (SoughtPart, &'static str) {
    (SoughtPart::Node(place), name)
}

/// A property asked for by another of the match is judged by the values of
/// one route: `(a:A)-[:R]->(b:B {n: a.n})`, also when a write of either
/// property, or of a node the pattern asks nothing else of, completes it.
#[test]
fn a_property_asked_for_by_another_is_judged_by_both() {
    let by = |end| {
        path_where(
            pattern(&["A"], &[]),
            vec![(related(&["R"], Crossing::Along, &[]), 1..=1, end)],
            vec![equals(of_node(1, "n"), of_node(0, "n"))],
        )
    };
    let sought = by(pattern(&["B"], &[]));
    let of_any = by(pattern(&[], &[]));
    let n = |n| [("n", Value::Int(n))];
    let (engine, _dir) = engine();
    write(&engine, 1, &["A"], &n(1));
    write(&engine, 2, &["B"], &n(2));
    write(&engine, 3, &["A"], &n(2));
    let view = engine.snapshot();
    link(&engine, "R", 1, 2);
    assert_eq!(unseen_path(&engine, &sought, view), None, "1 is not 2");
    let linked = engine.snapshot();
    write(&engine, 2, &["B"], &n(1));
    assert_eq!(unseen_path(&engine, &sought, linked), Some(2));
    assert_eq!(unseen_path(&engine, &of_any, linked), Some(2));
    write(&engine, 2, &["B"], &n(2));
    link(&engine, "R", 3, 2);
    assert_eq!(unseen_path(&engine, &sought, view), Some(3));

    let (engine, _dir) = super::tests::engine();
    write(&engine, 1, &["A"], &[]);
    write(&engine, 2, &["B"], &[]);
    let view = engine.snapshot();
    link(&engine, "R", 1, 2);
    assert_eq!(
        unseen_path(&engine, &sought, view),
        Some(1),
        "neither holds it"
    );
}

/// A node alone asked for by its own properties, or for lacking one, and a
/// relationship by the node it leaves.
#[test]
fn a_condition_reads_whatever_the_match_holds() {
    let own = path_where(
        pattern(&["A"], &[]),
        Vec::new(),
        vec![equals(of_node(0, "n"), of_node(0, "m"))],
    );
    let lacks = SoughtCondition::new(SoughtPart::Node(0), Vec::new(), 0, |candidate| {
        Ok(match candidate.elements {
            [Some(SoughtElement::Node { record, .. })] => record.get_extra("n").is_none(),
            _ => false,
        })
    });
    let lacking = path_where(pattern(&["A"], &[]), Vec::new(), vec![lacks]);
    let (engine, _dir) = engine();
    let view = engine.snapshot();
    write(
        &engine,
        1,
        &["A"],
        &[("n", Value::Int(1)), ("m", Value::Int(2))],
    );
    assert_eq!(unseen_path(&engine, &own, view), None);
    assert_eq!(unseen_path(&engine, &lacking, view), None);
    write(
        &engine,
        1,
        &["A"],
        &[("n", Value::Int(2)), ("m", Value::Int(2))],
    );
    assert_eq!(unseen_path(&engine, &own, view), Some(1));
    write(&engine, 1, &["A"], &[("m", Value::Int(2))]);
    assert_eq!(unseen_path(&engine, &lacking, view), Some(1));

    const WEIGHT: u32 = 7;
    let weighing = path_where(
        pattern(&["A"], &[]),
        vec![(
            related(&["R"], Crossing::Along, &[]),
            1..=2,
            pattern(&["B"], &[]),
        )],
        vec![equals((SoughtPart::Relationship(0), "w"), of_node(0, "m"))],
    );
    let weigh = |source, target, w| {
        let record = encode_edge_props(&[(WEIGHT, Value::Int(w))]).expect("encode");
        let key = encode_edgeprop_key("R", node(source), node(target));
        engine
            .put(Partition::EdgeProp, &key, &record)
            .expect("properties");
    };
    name_field(&engine, WEIGHT, "w");
    write(&engine, 2, &["C"], &[]);
    write(&engine, 3, &["B"], &[]);
    let view = engine.snapshot();
    link(&engine, "R", 1, 2);
    link(&engine, "R", 2, 3);
    weigh(1, 2, 2);
    assert_eq!(
        unseen_path(&engine, &weighing, view),
        None,
        "one of the two"
    );
    weigh(2, 3, 2);
    let found = unseen_path(&engine, &weighing, view);
    assert!(found.is_some(), "each one crossed weighs it");
    weigh(1, 2, 3);
    assert_eq!(unseen_path(&engine, &weighing, view), None);
}

/// A constant asked of a computed property goes by the value it has at the
/// instant the statement evaluates it, which no row keeps.
#[test]
fn a_computed_property_is_asked_for_at_the_instant_of_the_statement() {
    use coordinode_core::schema::computed::TtlScope;

    let (engine, _dir) = engine();
    let mut session = LabelSchema::new_node_id("Session");
    session.add_property(PropertyDef::computed(
        "left",
        ComputedSpec::Ttl {
            duration_secs: 60,
            anchor_field: "since".into(),
            scope: TtlScope::Node,
            target_field: None,
        },
    ));
    super::super::tests::store_label_schema(&engine, &session);
    let view = engine.snapshot();
    write(&engine, 1, &["Session"], &[("since", Value::Timestamp(0))]);
    let asking = |left, second: i64| {
        let sought = pattern(&["Session"], &[("left", Value::Int(left))]);
        unseen(&engine, &[sought.evaluated_at(second * 1_000_000)], view)
    };
    assert_eq!(asking(50, 10), Some(1));
    assert_eq!(asking(50, 20), None, "40 are left");
    assert_eq!(asking(0, 70), None, "it has run out");
}

/// A name at two places of a path is one node: a relationship to another
/// node of the pattern is no loop, and neither is a triangle left open.
#[test]
fn a_name_at_two_places_of_a_path_is_one_node() {
    let r = || related(&["R"], Crossing::Along, &[]);
    let a = || pattern(&["A"], &[]);
    let loops = path(a(), vec![(r(), 1..=1, a().same_as(0))]);
    let triangle = path(
        a(),
        vec![
            (r(), 1..=1, a()),
            (r(), 1..=1, a()),
            (r(), 1..=1, a().same_as(0)),
        ],
    );
    let (engine, _dir) = engine();
    for id in 1..=4 {
        write(&engine, id, &["A"], &[]);
    }
    let view = engine.snapshot();
    link(&engine, "R", 1, 2);
    link(&engine, "R", 2, 3);
    link(&engine, "R", 3, 4);
    write(&engine, 2, &["A"], &[("n", Value::Int(1))]);
    assert_eq!(unseen_path(&engine, &loops, view), None);
    assert_eq!(unseen_path(&engine, &triangle, view), None);
    link(&engine, "R", 3, 1);
    assert_eq!(unseen_path(&engine, &loops, view), None);
    assert!(unseen_path(&engine, &triangle, view).is_some());

    let view = engine.snapshot();
    link(&engine, "R", 4, 4);
    assert_eq!(unseen_path(&engine, &loops, view), Some(4));
}

/// A relationship asked for by its properties is there once one of the pair
/// holds them, by its own record or by the key that tells it from the
/// others: the write of its properties completes the path.
#[test]
fn a_property_of_a_relationship_completes_a_path() {
    const WEIGHT: u32 = 7;
    let weighing = |w| related(&["R"], Crossing::Along, &[("w", WEIGHT, Value::Int(w))]);
    let sought = a_to_b(weighing(1));
    let in_hand = path(
        SoughtNode::in_hand(node(1)),
        vec![(weighing(1), 1..=1, SoughtNode::in_hand(node(2)))],
    );
    let both = [sought, in_hand];
    let weigh = |engine: &StorageEngine, key: &[u8], w| {
        let record = encode_edge_props(&[(WEIGHT, Value::Int(w))]).expect("encode");
        engine
            .put(Partition::EdgeProp, key, &record)
            .expect("properties");
    };
    let (engine, _dir, _) = ends();
    link(&engine, "R", 1, 2);
    let view = engine.snapshot();
    weigh(&engine, &encode_edgeprop_key("R", node(1), node(2)), 2);
    weigh(&engine, &encode_edgeprop_key("R", node(1), node(20)), 1);
    for sought in &both {
        assert_eq!(unseen_path(&engine, sought, view), None);
    }
    weigh(&engine, &encode_edgeprop_key("R", node(1), node(2)), 1);
    for sought in &both {
        assert_eq!(unseen_path(&engine, sought, view), Some(1));
    }

    let view = engine.snapshot();
    let instance = encode_discriminated_edgeprop_key("R", node(1), node(2), &Value::Int(3))
        .expect("a value that tells relationships apart");
    let nothing = encode_edge_props(&[]).expect("encode");
    engine
        .put(Partition::EdgeProp, &instance, &nothing)
        .expect("the instance");
    let third = a_to_b(weighing(3));
    assert_eq!(unseen_path(&engine, &third, view), Some(1), "by its key");
    assert_eq!(unseen_path(&engine, &a_to_b(weighing(4)), view), None);
}

/// Between two nodes in hand only their relationship is looked at: another
/// one from the same node, and a node written, tell nothing.
#[test]
fn a_relationship_between_nodes_in_hand_is_looked_up() {
    let between = |crossing| {
        path(
            SoughtNode::in_hand(node(1)),
            vec![(
                related(&["R"], crossing, &[]),
                1..=1,
                SoughtNode::in_hand(node(2)),
            )],
        )
    };
    let (engine, _dir, view) = ends();
    write(&engine, 1, &["A"], &[("n", Value::Int(1))]);
    link(&engine, "R", 1, 3);
    link(&engine, "R", 2, 1);
    assert_eq!(unseen_path(&engine, &between(Crossing::Along), view), None);
    let against = between(Crossing::Against);
    assert_eq!(unseen_path(&engine, &against, view), Some(2));
    let before = engine.snapshot();
    link(&engine, "R", 1, 2);
    let along = between(Crossing::Along);
    assert_eq!(unseen_path(&engine, &along, before), Some(1));
    assert_eq!(unseen_path(&engine, &against, before), None, "seen before");
}

/// A node in hand that is also asked for a label or a value is a match once
/// it has them: another node given them tells nothing, by its row or by the
/// entries of an index.
#[test]
fn a_node_in_hand_is_judged_by_what_is_asked_of_it() {
    let asked = || pattern(&["Vip"], &[("n", Value::Int(1))]);
    let (engine, _dir) = engine();
    for id in 1..=2 {
        write(&engine, id, &["A"], &[("n", Value::Int(1))]);
    }
    let view = engine.snapshot();
    let given = [("n", Value::Int(1))];
    write(&engine, 2, &["Vip"], &given);
    index(&engine, 2, &Value::Int(1));
    for sought in [asked(), indexed(asked())] {
        assert_eq!(
            unseen(&engine, std::slice::from_ref(&sought), view),
            Some(2)
        );
        assert_eq!(unseen(&engine, &[sought.being(node(1))], view), None);
    }
    write(&engine, 1, &["Vip"], &given);
    index(&engine, 1, &Value::Int(1));
    for sought in [asked(), indexed(asked())] {
        let of_one = sought.being(node(1));
        assert_eq!(unseen(&engine, &[of_one], view), Some(1));
    }
}

/// The relationship between two nodes in hand is there, and the label asked
/// of one of them is given since: that completes the path, and the same
/// label given to another node does not. Without the label a new
/// relationship between them completes nothing.
#[test]
fn a_label_given_to_a_node_in_hand_completes_its_path() {
    let sought = path(
        SoughtNode::in_hand(node(1)),
        vec![(
            related(&["R"], Crossing::Along, &[]),
            1..=1,
            pattern(&["Vip"], &[]).being(node(2)),
        )],
    );
    let (engine, _dir) = engine();
    for id in 1..=3 {
        write(&engine, id, &["A"], &[]);
    }
    let before = engine.snapshot();
    link(&engine, "R", 1, 2);
    link(&engine, "R", 1, 3);
    assert_eq!(unseen_path(&engine, &sought, before), None);
    let view = engine.snapshot();
    write(&engine, 3, &["Vip"], &[]);
    assert_eq!(unseen_path(&engine, &sought, view), None);
    write(&engine, 2, &["Vip"], &[]);
    assert_eq!(unseen_path(&engine, &sought, view), Some(2));
}

/// A relationship taken away again completes nothing, and one added in a
/// batch does.
#[test]
fn a_relationship_is_judged_as_it_stands() {
    let sought = a_to_b(related(&["R"], Crossing::Along, &[]));
    let (engine, _dir, view) = ends();
    let (forward, reverse) = lists("R", 1, 2);
    let merge = |key: &[u8], operand: &[u8]| {
        engine.merge(Partition::Adj, key, operand).expect("merge");
    };
    link(&engine, "R", 1, 2);
    merge(&forward, &encode_remove(2));
    merge(&reverse, &encode_remove(1));
    assert_eq!(unseen_path(&engine, &sought, view), None);

    merge(&forward, &encode_add_batch(&[5, 2]));
    merge(&reverse, &encode_add(1));
    assert_eq!(unseen_path(&engine, &sought, view), Some(1));
}

/// A view held as a transaction holds its own, with no history kept besides:
/// a relationship committed past it is still told to be new once the store
/// has compacted its lists. That the relationship is there would not tell
/// that: it stays there when the view is let go, and the bound the store
/// keeps commits apart from moves past it.
#[test]
fn a_held_view_tells_a_relationship_is_new_after_a_compaction() {
    let dir = TempDir::new().expect("tempdir");
    let engine = StorageEngine::open_with_oracle(&config(&dir), Arc::new(TimestampOracle::new()))
        .expect("open");
    engine.set_retention_window(Duration::ZERO);
    write(&engine, 1, &["A"], &[]);
    write(&engine, 2, &["B"], &[]);
    let (view, held) = engine.pin_snapshot();
    link(&engine, "R", 1, 2);
    let (forward, _) = lists("R", 1, 2);
    let is_there = || {
        let list = engine.get(Partition::Adj, &forward).expect("read");
        let (_, list) = crate::engine::claims::evaluate::posting(&forward, list.as_deref(), None)
            .expect("decode");
        list.contains(2)
    };
    let compact = || {
        engine.persist().expect("flush");
        engine.major_compact(Partition::Adj).expect("compact");
    };

    compact();
    assert!(engine.gc_watermark() <= view, "the view is held");
    assert!(is_there());
    assert!(
        engine
            .may_have_changed_since(Partition::Adj, view)
            .expect("the highest write")
    );
    let only = || Bound::Included(forward.clone());
    let added = engine
        .adjacency_added_since((only(), only()), view, None)
        .expect("the changes");
    let added: Vec<_> = added
        .iter()
        .map(|a| (&a.members[..], a.commit_ts))
        .collect();
    assert!(
        matches!(added[..], [(&[2], commit_ts)] if commit_ts >= view),
        "{added:?}"
    );
    let sought = a_to_b(related(&["R"], Crossing::Along, &[]));
    assert_eq!(unseen_path(&engine, &sought, view), Some(1));

    drop(held);
    compact();
    assert!(engine.gc_watermark() > view, "nothing holds it");
    assert!(is_there());
}

/// What is read to decide is the statement's: its cancellation stops the
/// search and its memory limit bounds what the search remembers.
#[test]
fn the_search_is_paid_for_by_the_statement() {
    let (engine, _dir, view) = ends();
    let many: Vec<u64> = (100..4_100).collect();
    let (forward, _) = lists("R", 1, 0);
    engine
        .merge(Partition::Adj, &forward, &encode_add_batch(&many))
        .expect("merge");
    let sought = [a_to_b(related(&["R"], Crossing::Along, &[]))];
    let search = |budget: &QueryBudget| {
        committed_since(&engine, &sought, view, &BTreeMap::new(), Some(budget))
    };

    let small = QueryBudget::new(16 << 10);
    assert!(matches!(
        search(&small),
        Err(StorageError::Budget(BudgetStop::Memory { .. }))
    ));
    assert_eq!(small.memory_used(), 0, "given back");

    let cancel = CancelFlag::new();
    let cancelled = QueryBudget::new(64 << 20).with_cancel(cancel.clone());
    cancel.cancel();
    assert!(matches!(
        search(&cancelled),
        Err(StorageError::Budget(BudgetStop::Cancelled))
    ));

    let enough = QueryBudget::new(64 << 20);
    assert_eq!(search(&enough).expect("decide"), None);
    assert_eq!(enough.memory_used(), 0, "given back");
}

/// The properties of a relationship are paid for before they are decoded,
/// wherever they are read: asked for by value, to tell the relationships of a
/// pair apart, and by a condition. The record ends in a value of no kind, so
/// a refusal over memory is one that came before decoding it.
#[test]
fn properties_of_a_relationship_are_paid_for_before_they_are_decoded() {
    const WEIGHT: u32 = 7;
    const LARGE: usize = 1 << 20;
    let weighing = || related(&["R"], Crossing::Along, &[("w", WEIGHT, Value::Int(1))]);
    let to_b = |relationship| (relationship, 1..=1, pattern(&["B"], &[]));
    let weighs = SoughtCondition::new(SoughtPart::Relationship(0), Vec::new(), 0, |candidate| {
        Ok(matches!(
            candidate.elements,
            [Some(SoughtElement::Relationship(crossed))]
                if crossed.stored.iter().any(|(_, value)| *value == Value::Int(1))
        ))
    });
    let by_condition = path_where(
        pattern(&["A"], &[]),
        vec![to_b(related(&["R"], Crossing::Along, &[]))],
        vec![weighs],
    );
    // Two hops of one type need to know its relationships from each other.
    let told_apart = path(
        pattern(&["A"], &[]),
        vec![to_b(weighing()), to_b(weighing())],
    );
    let large = Value::String("x".repeat(LARGE));
    let whole = encode_edge_props(&[(1, large), (WEIGHT, Value::Int(1)), (9, Value::Null)])
        .expect("encode");
    let mut broken = whole.clone();
    let kind = broken.len() - b"Null".len();
    broken[kind..].copy_from_slice(b"Nope");

    for (name, sought) in [
        ("by value", a_to_b(weighing())),
        ("told apart", told_apart),
        ("by a condition", by_condition),
    ] {
        let several = name == "told apart";
        let (engine, _dir) = engine();
        super::super::tests::define(&engine, "R", several, false);
        for (id, field) in [(1, "text"), (WEIGHT, "w"), (9, "nothing")] {
            name_field(&engine, id, field);
        }
        write(&engine, 1, &["A"], &[]);
        write(&engine, 2, &["B"], &[]);
        let key = if several {
            encode_discriminated_edgeprop_key("R", node(1), node(2), &text("x")).expect("a key")
        } else {
            encode_edgeprop_key("R", node(1), node(2))
        };
        let store = |record: &[u8]| {
            engine
                .put(Partition::EdgeProp, &key, record)
                .expect("the record");
        };
        store(&broken);
        if several {
            // All there before: the way along both starts at a node written
            // since.
            link(&engine, "R", 1, 2);
            write(&engine, 3, &["B"], &[]);
            link(&engine, "R", 2, 3);
            let next = encode_discriminated_edgeprop_key("R", node(2), node(3), &text("x"));
            let one = encode_edge_props(&[(WEIGHT, Value::Int(1))]).expect("encode");
            engine
                .put(Partition::EdgeProp, &next.expect("a key"), &one)
                .expect("the next one");
        }
        let view = engine.snapshot();
        if several {
            write(&engine, 2, &["B"], &[("n", Value::Int(1))]);
        } else {
            link(&engine, "R", 1, 2);
        }
        let sought = [sought];
        let search = |budget: &QueryBudget| {
            let found = committed_since(&engine, &sought, view, &BTreeMap::new(), Some(budget));
            assert_eq!(budget.memory_used(), 0, "{name}: given back");
            found
        };

        let small = search(&QueryBudget::new(LARGE as u64 / 2));
        assert!(
            matches!(small, Err(StorageError::Budget(BudgetStop::Memory { .. }))),
            "{name}: {small:?}"
        );
        let decoded = search(&QueryBudget::new(64 << 20));
        assert!(
            matches!(decoded, Err(StorageError::Serialization(_))),
            "{name}: {decoded:?}"
        );

        store(&whole);
        let enough = QueryBudget::new(64 << 20);
        assert!(search(&enough).expect(name).is_some(), "{name}");
        assert!(enough.memory_peak() >= LARGE as u64, "{name}: paid for");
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
    name_field(&engine, field, "email");
    let mut record = NodeRecord::new(label);
    record.set(field, text("a"));
    put(&engine, 1, &record);
    let sought = [pattern(&["User"], &[("email", text("a"))])];
    assert_eq!(unseen(&engine, &sought, view), Some(1));
}

/// A condition is judged on the names of all a node or a relationship holds:
/// one under an id without a name is an error of the store, whatever the
/// condition would say, and a name is paid for before it is kept.
/// Bug prevented: the names were taken from a copy of the dictionary, where
/// an id it lacked passed for a property the record did not have.
#[test]
fn a_condition_is_not_judged_on_a_property_without_a_name() {
    use coordinode_core::graph::intern::DictionaryError;

    const FIELD: u32 = 9;
    // Long, and short enough for the key it is found by.
    const LONG: usize = 60 << 10;
    for part in [SoughtPart::Node(1), SoughtPart::Relationship(0)] {
        let (engine, _dir, view) = ends();
        if part == SoughtPart::Node(1) {
            let mut end = NodeRecord::new(bind(&engine, "B"));
            end.set(FIELD, Value::Int(1));
            put(&engine, 2, &end);
        } else {
            let stored = encode_edge_props(&[(FIELD, Value::Int(1))]).expect("encode");
            let key = encode_edgeprop_key("R", node(1), node(2));
            engine
                .put(Partition::EdgeProp, &key, &stored)
                .expect("the record");
        }
        link(&engine, "R", 1, 2);
        let anything = SoughtCondition::new(part, Vec::new(), 0, |_| Ok(true));
        let hop = related(&["R"], Crossing::Along, &[]);
        let sought = [path_where(
            pattern(&["A"], &[]),
            vec![(hop, 1..=1, pattern(&["B"], &[]))],
            vec![anything],
        )];
        let search = |budget: &QueryBudget| {
            committed_since(&engine, &sought, view, &BTreeMap::new(), Some(budget))
        };

        let unnamed = search(&QueryBudget::new(64 << 20));
        assert!(
            matches!(
                unnamed,
                Err(StorageError::FieldDictionary(DictionaryError::Unbound(
                    FIELD
                )))
            ),
            "{part:?}: {unnamed:?}"
        );
        name_field(&engine, FIELD, &"n".repeat(LONG));
        let small = QueryBudget::new(LONG as u64);
        let refused = search(&small);
        assert!(
            matches!(
                refused,
                Err(StorageError::Budget(BudgetStop::Memory { .. }))
            ),
            "{part:?}: {refused:?}"
        );
        assert_eq!(small.memory_used(), 0, "{part:?}: given back");
        let found = search(&QueryBudget::new(4 * LONG as u64)).expect("decide");
        assert!(found.is_some(), "{part:?}");
    }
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

/// Looking a value up in an index is the statement's: the key the entries are
/// read by is paid for before it is made, and a lookup that finds nothing is
/// counted, so that a cancelled statement ends among many of them. Nothing is
/// read, or paid for, when nothing was written since the view.
/// Bug prevented: the copies of a long value were made outside the limit, and
/// lookups without an entry were not counted at all.
#[test]
fn a_lookup_by_entries_is_paid_for_and_counted_when_it_finds_nothing() {
    // Long, and short enough for the key of an index entry.
    const LONG: usize = 32 << 10;
    const MANY: u64 = 2 * coordinode_core::budget::CHECK_EVERY;
    let (engine, _dir) = engine();
    let decide = |sought: &[SoughtMatch], view, budget: &QueryBudget| {
        let found = committed_since(&engine, sought, view, &BTreeMap::new(), Some(budget));
        assert_eq!(budget.memory_used(), 0, "given back");
        found.map(|unseen| unseen.map(|unseen| unseen.node.as_raw()))
    };
    let by_index = |value: Value| {
        let sought = pattern(&["User"], &[("email", value)]);
        SoughtMatch::Node(indexed(sought))
    };
    let long = "x".repeat(LONG);
    let one = [by_index(text(&long))];
    let many: Vec<_> = (0..MANY).map(|n| by_index(Value::Int(n as i64))).collect();

    // The ordinary case: nothing was written since.
    let view = engine.snapshot();
    let none = QueryBudget::new(0);
    assert_eq!(decide(&one, view, &none).expect("nothing to read"), None);
    assert_eq!(decide(&many, view, &none).expect("nothing to read"), None);
    assert_eq!(none.work_done(), 0);

    // Another node was: every value is looked up, and none is there.
    write(&engine, 1, &["User"], &[("email", text("another"))]);
    let short = decide(&one, view, &QueryBudget::new(LONG as u64));
    assert!(
        matches!(short, Err(StorageError::Budget(BudgetStop::Memory { .. }))),
        "{short:?}"
    );
    let enough = QueryBudget::new(8 * LONG as u64);
    assert_eq!(decide(&one, view, &enough).expect("decide"), None);

    let counting = QueryBudget::new(64 << 20);
    assert_eq!(decide(&many, view, &counting).expect("decide"), None);
    assert_eq!(counting.work_done(), MANY, "a unit for each lookup");
    let cancelled = QueryBudget::new(64 << 20);
    cancelled.cancel();
    let stopped = decide(&many, view, &cancelled);
    assert!(
        matches!(stopped, Err(StorageError::Budget(BudgetStop::Cancelled))),
        "{stopped:?}"
    );
    assert!(cancelled.work_done() < MANY, "it ended among them");

    // One written with the value is found with the same room.
    index(&engine, 2, &text(&long));
    write(&engine, 2, &["User"], &[("email", text(&long))]);
    let enough = QueryBudget::new(8 * LONG as u64);
    assert_eq!(decide(&one, view, &enough).expect("decide"), Some(2));
}

/// Two large documents are told apart where the statement still may, by their
/// keys alone and without a copy, and a list compares by position however
/// alike the keys of two are. Bug prevented: the keys of both were taken to
/// their end uncounted when they told the documents apart.
#[test]
fn documents_are_told_apart_within_the_statement() {
    use coordinode_core::budget::CHECK_EVERY;
    const MEMBERS: u64 = 64 * CHECK_EVERY;
    let document = |members: core::ops::Range<u64>| {
        Value::Document(rmpv::Value::Array(members.map(rmpv::Value::from).collect()))
    };
    let (one, other) = (document(0..MEMBERS), document(1..MEMBERS + 1));

    let budget = QueryBudget::new(0);
    assert!(!same_content(&one, &other, &[], Some(&budget)).expect("decide"));
    assert!(budget.work_done() >= 2 * MEMBERS, "both keys are counted");
    let cancelled = QueryBudget::new(0);
    cancelled.cancel();
    let stopped = same_content(&one, &other, &[], Some(&cancelled));
    assert!(
        matches!(stopped, Err(StorageError::Budget(BudgetStop::Cancelled))),
        "{stopped:?}"
    );
    assert!(cancelled.work_done() <= 2 * CHECK_EVERY, "it ended at once");

    // The same members in another order have one key.
    let list = |a: i64, b: i64| Value::Array(vec![Value::Int(a), Value::Int(b)]);
    let whole: &[&[String]] = &[&[]];
    let budget = QueryBudget::new(1 << 20);
    for (sets, same) in [(&[][..], false), (whole, true)] {
        let found = same_content(&list(1, 2), &list(2, 1), sets, Some(&budget));
        assert_eq!(found.expect("decide"), same);
        let documents = [list(1, 2), list(2, 1)].map(|v| Value::Document(v.to_rmpv()));
        let found = same_content(&documents[0], &documents[1], sets, Some(&budget));
        assert_eq!(found.expect("decide"), same);
    }
    assert_eq!(budget.memory_used(), 0, "given back");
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
    assert!(matches!(
        found(&engine, &sought, view),
        Err(StorageError::Serialization(_))
    ));
}

/// The room of a list is paid for before the list takes it, together with the
/// room it moves out of, and is all that stays paid for once it moved: an
/// item that holds nothing of its own is no free one.
#[test]
fn the_room_of_a_list_is_paid_for_before_it_is_taken() {
    let place = size_of::<Option<String>>() as u64;
    let budget = QueryBudget::new(6 * place);
    let mut paid = Some(budget.empty_charge());
    let mut list: Vec<Option<String>> = Vec::new();
    // Moving from two places to four holds six at once.
    for held in [1, 2, 4, 4] {
        make_room(&mut list, &mut paid).expect("room");
        list.push(None);
        assert_eq!(budget.memory_used(), held * place);
        assert_eq!(list.capacity() as u64, held);
    }
    let refused = make_room(&mut list, &mut paid);
    assert!(
        matches!(
            refused,
            Err(StorageError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    assert_eq!(list.capacity(), 4, "refused before it moved");
    drop(paid);
    assert_eq!(budget.memory_used(), 0, "given back");
}
