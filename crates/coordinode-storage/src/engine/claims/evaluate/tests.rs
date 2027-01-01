use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::merge::{encode_add, encode_remove};
use crate::engine::transaction::AdjOp;
use crate::error::StorageError;
use coordinode_core::txn::invariant::ClaimScope;
use std::collections::BTreeMap;
use tempfile::TempDir;

const GEN: u64 = 1;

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

/// Decide a claim for an attempt that has staged no point writes, which is
/// every case below except the ones about staged writes themselves.
fn decide(engine: &StorageEngine, claim: &Claim, staged: &[(Vec<u8>, AdjOp)]) -> Verdict {
    let no_points = BTreeMap::new();
    // An attempt whose view is the current state: nothing has been written
    // since it, which is the case every test here but the destruction ones.
    evaluate(engine, claim, staged, &no_points, engine.snapshot()).expect("evaluate")
}

fn node(id: u64) -> NodeId {
    NodeId::from_raw(id)
}

use coordinode_core::txn::invariant::{CardinalityBound, CardinalityMeasure};

fn bound(node_id: u64, bound: CardinalityBound) -> Claim {
    Claim::new(
        ClaimScope::Incident {
            node: node(node_id),
            edge_type: "OWNS".to_string(),
            direction: Direction::Outgoing,
        },
        ClaimPredicate::CardinalityBound {
            measure: CardinalityMeasure::DistinctNeighbours,
            bound,
            trend: coordinode_core::txn::invariant::CountTrend::Changes,
        },
        GEN,
    )
}

/// A bound of `measure` on `node`'s `edge_type` edges in `direction`.
fn counted(
    node_id: u64,
    edge_type: &str,
    direction: Direction,
    measure: CardinalityMeasure,
    bound: CardinalityBound,
) -> Claim {
    Claim::new(
        ClaimScope::Incident {
            node: node(node_id),
            edge_type: edge_type.to_string(),
            direction,
        },
        ClaimPredicate::CardinalityBound {
            measure,
            bound,
            trend: coordinode_core::txn::invariant::CountTrend::Changes,
        },
        GEN,
    )
}

/// Publish the definition of `name`, discriminated by a string `context`
/// when `discriminated`, temporal when `temporal`, at revision 1.
pub(super) fn define(engine: &StorageEngine, name: &str, discriminated: bool, temporal: bool) {
    use coordinode_core::schema::definition::{
        EdgeTypeSchema, PropertyDef, PropertyType, encode_edge_type_current_revision_key,
        encode_edge_type_schema_key,
    };
    let mut schema = EdgeTypeSchema::new(name);
    schema.set_temporal(temporal);
    schema.add_property(PropertyDef::new("context", PropertyType::String).not_null());
    schema
        .resolve_identity(discriminated.then_some("context"))
        .expect("resolve");
    engine
        .put(
            Partition::Schema,
            &encode_edge_type_schema_key(name, 1),
            &schema.to_msgpack().expect("encode"),
        )
        .expect("definition");
    engine
        .put(
            Partition::Schema,
            &encode_edge_type_current_revision_key(name),
            &1u64.to_be_bytes(),
        )
        .expect("pointer");
}

/// The edge-property key of the instance of `(source, target)` under
/// `edge_type` identified by `disc`.
fn instance_key(edge_type: &str, source: u64, target: u64, disc: &[u8]) -> Vec<u8> {
    let mut key = coordinode_core::graph::edge::temporal_edgeprop_pair_prefix(
        edge_type,
        node(source),
        node(target),
    );
    key.extend_from_slice(disc);
    key
}

/// An adjacency posting that does not decode is an error, never an empty
/// set: read as empty it would confirm an observed absence and an unchanged
/// incident set that the stored data may well contradict.
#[test]
fn a_posting_that_does_not_decode_decides_nothing() {
    let (engine, _d) = engine();
    let key = encode_adj_key_forward("AT", node(1));
    engine
        .put(Partition::Adj, &key, &[0xFF, 0xFE, 0xFD])
        .expect("store bytes that are not a posting");
    let no_points = BTreeMap::new();
    let view = engine.snapshot();

    let absent = Claim::new(
        ClaimScope::Pair {
            source: node(1),
            target: node(2),
            edge_type: "AT".to_string(),
        },
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Absent,
        },
        GEN,
    );
    assert!(
        evaluate(&engine, &absent, &[], &no_points, view).is_err(),
        "an unreadable posting confirmed an absence"
    );

    let scan = Claim::new(
        ClaimScope::Incident {
            node: node(1),
            edge_type: "AT".to_string(),
            direction: Direction::Outgoing,
        },
        ClaimPredicate::IncidentSetComplete,
        GEN,
    );
    assert!(
        evaluate(&engine, &scan, &[], &no_points, view).is_err(),
        "an unreadable posting confirmed an unchanged set"
    );
}

/// An upper bound is decided against the neighbours actually stored.
#[test]
fn an_upper_bound_is_decided_against_stored_adjacency() {
    let (engine, _d) = engine();
    let key = encode_adj_key_forward("OWNS", node(1));

    // No edges: at-most-one holds.
    assert_eq!(
        decide(&engine, &bound(1, CardinalityBound::AtMostOne), &[]),
        Verdict::Holds
    );

    engine
        .merge(Partition::Adj, &key, &encode_add(2))
        .expect("merge");
    assert_eq!(
        decide(&engine, &bound(1, CardinalityBound::AtMostOne), &[]),
        Verdict::Holds,
        "one neighbour is within at-most-one"
    );

    engine
        .merge(Partition::Adj, &key, &encode_add(3))
        .expect("merge");
    assert_eq!(
        decide(&engine, &bound(1, CardinalityBound::AtMostOne), &[]),
        Verdict::Broken,
        "two neighbours are not"
    );
}

/// A lower bound refuses the state that would leave the set empty, which is
/// the removal side of the same protection.
#[test]
fn a_lower_bound_refuses_an_empty_result() {
    let (engine, _d) = engine();
    let key = encode_adj_key_forward("OWNS", node(1));
    engine
        .merge(Partition::Adj, &key, &encode_add(2))
        .expect("merge");

    assert_eq!(
        decide(&engine, &bound(1, CardinalityBound::AtLeastOne), &[]),
        Verdict::Holds
    );

    // The attempt stages the removal of the only neighbour: the post-state it
    // would leave is what the bound is decided against, not the state before.
    let staged = vec![(key.clone(), AdjOp::Remove(2))];
    assert_eq!(
        decide(&engine, &bound(1, CardinalityBound::AtLeastOne), &staged),
        Verdict::Broken,
        "the bound is decided against the post-state the attempt would leave"
    );
}

/// The attempt's own staged writes count, so a node and its mandatory edge
/// created together are a valid post-state even though the edge is not yet in
/// the engine.
#[test]
fn the_attempts_own_writes_are_part_of_the_post_state() {
    let (engine, _d) = engine();
    let key = encode_adj_key_forward("OWNS", node(5));

    // Nothing stored: a lower bound is broken.
    assert_eq!(
        decide(&engine, &bound(5, CardinalityBound::AtLeastOne), &[]),
        Verdict::Broken
    );

    // The same attempt stages the edge: the post-state satisfies the bound,
    // and the intermediate absence is not a violation.
    let staged = vec![(key, AdjOp::Add(6))];
    assert_eq!(
        decide(&engine, &bound(5, CardinalityBound::AtLeastOne), &staged),
        Verdict::Holds
    );
}

/// Staged writes are applied in order, so an add followed by a remove leaves
/// nothing and a remove followed by an add leaves the member.
#[test]
fn staged_writes_are_applied_in_the_order_they_were_staged() {
    let (engine, _d) = engine();
    let key = encode_adj_key_forward("OWNS", node(1));

    let add_then_remove = vec![
        (key.clone(), AdjOp::Add(2)),
        (key.clone(), AdjOp::Remove(2)),
    ];
    assert_eq!(
        decide(
            &engine,
            &bound(1, CardinalityBound::AtLeastOne),
            &add_then_remove
        ),
        Verdict::Broken,
        "add then remove leaves the set empty"
    );

    let remove_then_add = vec![(key.clone(), AdjOp::Remove(2)), (key, AdjOp::Add(2))];
    assert_eq!(
        decide(
            &engine,
            &bound(1, CardinalityBound::AtLeastOne),
            &remove_then_add
        ),
        Verdict::Holds,
        "remove then add leaves the member"
    );
}

/// A pair claim is decided against whether the pair is adjacent, in both
/// directions of the observation.
#[test]
fn a_pair_claim_is_decided_against_adjacency() {
    let (engine, _d) = engine();
    let key = encode_adj_key_forward("TAGGED", node(1));
    let scope = ClaimScope::Pair {
        source: node(1),
        target: node(2),
        edge_type: "TAGGED".to_string(),
    };
    let saw_absent = Claim::new(
        scope.clone(),
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Absent,
        },
        GEN,
    );
    let saw_present = Claim::new(
        scope,
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Present,
        },
        GEN,
    );

    assert_eq!(decide(&engine, &saw_absent, &[]), Verdict::Holds);
    assert_eq!(decide(&engine, &saw_present, &[]), Verdict::Broken);

    engine
        .merge(Partition::Adj, &key, &encode_add(2))
        .expect("merge");
    assert_eq!(
        decide(&engine, &saw_absent, &[]),
        Verdict::Broken,
        "the absence the attempt observed is gone"
    );
    assert_eq!(decide(&engine, &saw_present, &[]), Verdict::Holds);
}

/// The attempt's own staging is not what decides its observation: it is
/// usually the reason the pair looks different, and refusing it for that would
/// refuse every statement that acted on what it saw.
#[test]
fn a_pair_claim_is_not_broken_by_the_attempts_own_edge() {
    let (engine, _d) = engine();
    let key = encode_adj_key_forward("TAGGED", node(1));
    let saw_absent = Claim::new(
        ClaimScope::Pair {
            source: node(1),
            target: node(2),
            edge_type: "TAGGED".to_string(),
        },
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Absent,
        },
        GEN,
    );

    let staged = vec![(key, AdjOp::Add(2))];
    assert_eq!(
        decide(&engine, &saw_absent, &staged),
        Verdict::Holds,
        "creating the edge the absence called for is not a violation of it"
    );
}

/// Somebody else made the pair adjacent after the attempt looked: the
/// observation the attempt built on is gone, and the two write different keys,
/// so nothing else would have caught it.
#[test]
fn a_pair_claim_is_broken_by_a_change_under_the_attempt() {
    let (engine, _d) = engine();
    let key = encode_adj_key_forward("TAGGED", node(1));
    let view = engine.snapshot();
    engine
        .merge(Partition::Adj, &key, &encode_add(2))
        .expect("merge");

    let saw_absent = Claim::new(
        ClaimScope::Pair {
            source: node(1),
            target: node(2),
            edge_type: "TAGGED".to_string(),
        },
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Absent,
        },
        GEN,
    );
    let no_points = BTreeMap::new();
    assert_eq!(
        evaluate(&engine, &saw_absent, &[], &no_points, view).expect("evaluate"),
        Verdict::Broken
    );
}

/// A removal of an unrelated neighbour does not disturb a pair claim about a
/// different target.
#[test]
fn a_pair_claim_ignores_other_neighbours() {
    let (engine, _d) = engine();
    let key = encode_adj_key_forward("TAGGED", node(1));
    engine
        .merge(Partition::Adj, &key, &encode_add(9))
        .expect("merge");

    let claim = Claim::new(
        ClaimScope::Pair {
            source: node(1),
            target: node(2),
            edge_type: "TAGGED".to_string(),
        },
        ClaimPredicate::PairAdjacency {
            observed: Adjacency::Absent,
        },
        GEN,
    );
    assert_eq!(
        decide(&engine, &claim, &[]),
        Verdict::Holds,
        "another neighbour is not this pair"
    );
}

/// An endpoint claim is about destruction, not about existence: a node row
/// that is simply absent, and that nobody has written since the attempt's
/// view, is not a node that was taken away from it.
#[test]
fn an_endpoint_claim_admits_a_node_that_was_never_written() {
    let (engine, _d) = engine();
    let claim = Claim::new(
        ClaimScope::Node(node(3)),
        ClaimPredicate::EndpointAlive,
        GEN,
    );
    assert_eq!(
        decide(&engine, &claim, &[]),
        Verdict::Holds,
        "refusing here would make every edge writer an enforcer of \
         referential integrity"
    );

    let key = coordinode_core::graph::node::encode_node_key(engine.node_shard(), node(3));
    engine.put(Partition::Node, &key, b"record").expect("put");
    assert_eq!(decide(&engine, &claim, &[]), Verdict::Holds);
}

/// The row was there when the attempt built its result and is gone now: that
/// is the destruction the claim guards against, and the only case in which an
/// absent row refuses.
#[test]
fn an_endpoint_claim_refuses_a_node_deleted_since_the_attempts_view() {
    let (engine, _d) = engine();
    let key = coordinode_core::graph::node::encode_node_key(engine.node_shard(), node(3));
    engine.put(Partition::Node, &key, b"record").expect("put");
    let view = engine.snapshot();
    engine.delete(Partition::Node, &key).expect("delete");

    let claim = Claim::new(
        ClaimScope::Node(node(3)),
        ClaimPredicate::EndpointAlive,
        GEN,
    );
    let no_points = BTreeMap::new();
    assert_eq!(
        evaluate(&engine, &claim, &[], &no_points, view).expect("evaluate"),
        Verdict::Broken,
        "the identity this attempt references was reclaimed under it"
    );
}

/// The node row is looked up in the shard the engine holds, not in shard zero:
/// a deployment whose statements run against another shard would otherwise
/// read another node's row, or none.
#[test]
fn an_endpoint_claim_reads_the_shard_the_engine_holds() {
    let (engine, _d) = engine();
    engine.set_node_shard(7);

    let held = coordinode_core::graph::node::encode_node_key(7, node(3));
    engine.put(Partition::Node, &held, b"record").expect("put");
    let view = engine.snapshot();
    engine.delete(Partition::Node, &held).expect("delete");

    // The same id in another shard is another node, and its surviving row is
    // no evidence about this one.
    let elsewhere = coordinode_core::graph::node::encode_node_key(0, node(3));
    engine
        .put(Partition::Node, &elsewhere, b"record")
        .expect("put");

    let claim = Claim::new(
        ClaimScope::Node(node(3)),
        ClaimPredicate::EndpointAlive,
        GEN,
    );
    let no_points = BTreeMap::new();
    assert_eq!(
        evaluate(&engine, &claim, &[], &no_points, view).expect("evaluate"),
        Verdict::Broken,
        "another shard's row is another node"
    );
}

/// A node of a temporal label exists only as versions under the per-version
/// key. Reading the plain row alone would call it dead and refuse every edge
/// attached to it.
#[test]
fn an_endpoint_claim_sees_a_node_stored_as_versions() {
    let (engine, _d) = engine();
    let claim = Claim::new(
        ClaimScope::Node(node(8)),
        ClaimPredicate::EndpointAlive,
        GEN,
    );
    let versioned =
        coordinode_core::graph::node::encode_temporal_node_key(engine.node_shard(), node(8), 1_700);
    engine
        .put(Partition::NodeHistory, &versioned, b"record")
        .expect("put");
    assert_eq!(
        decide(&engine, &claim, &[]),
        Verdict::Holds,
        "a version of the node is the node"
    );
}

/// The attempt's own point writes decide the endpoint in both directions: a
/// node it is creating is alive before anything is committed, and one it is
/// deleting is gone before the tombstone lands.
#[test]
fn an_endpoint_claim_reads_the_attempts_own_point_writes() {
    let (engine, _d) = engine();
    let claim = Claim::new(
        ClaimScope::Node(node(4)),
        ClaimPredicate::EndpointAlive,
        GEN,
    );
    let key = coordinode_core::graph::node::encode_node_key(engine.node_shard(), node(4));

    let mut staged_points = BTreeMap::new();
    staged_points.insert((Partition::Node, key.clone()), Some(b"record".to_vec()));
    assert_eq!(
        evaluate(&engine, &claim, &[], &staged_points, engine.snapshot()).expect("evaluate"),
        Verdict::Holds,
        "a node created by this attempt is alive for this attempt's own edge"
    );

    engine.put(Partition::Node, &key, b"record").expect("put");
    let mut deleted = BTreeMap::new();
    deleted.insert((Partition::Node, key), None);
    assert_eq!(
        evaluate(&engine, &claim, &[], &deleted, engine.snapshot()).expect("evaluate"),
        Verdict::Broken,
        "a node this attempt deletes is not one it may attach to"
    );
}

/// A destruction is the attempt's own intent, not a condition read from state,
/// so it is admitted here and excluded where it belongs: against the reference
/// rights other attempts hold.
#[test]
fn a_destruction_claim_is_admitted_by_the_evaluator() {
    let (engine, _d) = engine();
    let claim = Claim::new(
        ClaimScope::Node(node(3)),
        ClaimPredicate::EndpointDestroyed,
        GEN,
    );
    assert_eq!(
        decide(&engine, &claim, &[]),
        Verdict::Holds,
        "refusing this would refuse every deletion"
    );
}

/// An enumeration is invalidated by a member that joined the set after the
/// scan passed: the very member the scan could not have found, and the one
/// first-committer-wins cannot see either, because the two writes name
/// different keys.
#[test]
fn a_completed_scan_is_broken_by_a_member_that_joined_after_it() {
    let (engine, _d) = engine();
    let key = encode_adj_key_forward("OWNS", node(1));
    engine
        .merge(Partition::Adj, &key, &encode_add(2))
        .expect("merge");

    let scan = Claim::new(
        ClaimScope::Incident {
            node: node(1),
            edge_type: "OWNS".to_string(),
            direction: Direction::Outgoing,
        },
        ClaimPredicate::IncidentSetComplete,
        GEN,
    );
    assert_eq!(
        decide(&engine, &scan, &[]),
        Verdict::Holds,
        "nothing joined or left since the scan"
    );

    let view = engine.snapshot();
    engine
        .merge(Partition::Adj, &key, &encode_add(3))
        .expect("merge");
    let no_points = BTreeMap::new();
    assert_eq!(
        evaluate(&engine, &scan, &[], &no_points, view).expect("evaluate"),
        Verdict::Broken,
        "a member the scan never saw is exactly what completeness excludes"
    );
}

/// A cleanup condition was evaluated against one version of the record, so a
/// renewal that rewrites it invalidates the condition whatever it wrote.
#[test]
fn a_cleanup_condition_is_broken_by_a_renewal_of_the_record() {
    let (engine, _d) = engine();
    let key = coordinode_core::graph::node::encode_node_key(engine.node_shard(), node(42));
    engine.put(Partition::Node, &key, b"v1").expect("put");
    let observed = engine.snapshot();

    let cleanup = Claim::new(
        ClaimScope::Record(key.clone()),
        ClaimPredicate::CleanupCondition {
            observed_version: observed,
        },
        GEN,
    );
    assert_eq!(
        decide(&engine, &cleanup, &[]),
        Verdict::Holds,
        "the record still stands as the condition read it"
    );

    engine.put(Partition::Node, &key, b"v2").expect("touch");
    assert_eq!(
        decide(&engine, &cleanup, &[]),
        Verdict::Broken,
        "an ID-only later deletion would have missed this"
    );
}

use crate::engine::test_labels::bind;

/// The key of label `name`'s definition at `revision`, under its identity.
fn body_key(engine: &StorageEngine, name: &str, revision: u64) -> Vec<u8> {
    coordinode_core::schema::definition::encode_label_schema_key(bind(engine, name), revision)
}

/// The identities of `names`, each bound on its first use.
fn ids(engine: &StorageEngine, names: &[&str]) -> Vec<coordinode_core::schema::label_id::LabelId> {
    names.iter().map(|name| bind(engine, name)).collect()
}

/// Store `schema` as `label`'s current schema, the way DDL publishes it.
pub(super) fn store_label_schema(
    engine: &StorageEngine,
    schema: &coordinode_core::schema::definition::LabelSchema,
) {
    use coordinode_core::schema::definition::encode_label_current_revision_key;
    use coordinode_core::schema::label_id::{BindingState, LabelBinding};
    let id = bind(engine, &schema.name);
    engine
        .put(
            Partition::Schema,
            &body_key(engine, &schema.name, schema.schema_revision),
            &schema.to_msgpack().expect("encode schema"),
        )
        .expect("schema body");
    let binding = LabelBinding {
        id,
        revision: schema.schema_revision,
        state: BindingState::Declared,
    };
    engine
        .put(
            Partition::Schema,
            &encode_label_current_revision_key(&schema.name),
            &binding.encode(),
        )
        .expect("schema binding");
}

fn schema_claim(label: &str, predicate: ClaimPredicate) -> Claim {
    // Evaluation reads the schema in the evaluating engine's own namespace,
    // whatever namespace the scope names.
    Claim::new(
        ClaimScope::LabelSchema {
            namespace: coordinode_core::namespace::NamespaceId::from_raw(1),
            label: label.to_string(),
        },
        predicate,
        GEN,
    )
}

/// A write validated under the schema it read stays admissible only while
/// that schema is in force: a new revision breaks it, and so does a property
/// edited in place at the same revision.
#[test]
fn a_schema_read_is_broken_by_any_change_of_the_schema() {
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};

    let (engine, _d) = engine();
    let mut schema = LabelSchema::new_node_id("Doc");
    store_label_schema(&engine, &schema);
    let read = schema_claim(
        "Doc",
        ClaimPredicate::SchemaRead {
            revision: schema.schema_revision,
        },
    );
    let no_points = BTreeMap::new();
    let view = engine.snapshot();
    let at_view =
        |engine: &StorageEngine| evaluate(engine, &read, &[], &no_points, view).expect("evaluate");
    assert_eq!(at_view(&engine), Verdict::Holds);

    schema.add_property(PropertyDef::new("title", PropertyType::String).not_null());
    engine
        .put(
            Partition::Schema,
            &body_key(&engine, "Doc", schema.schema_revision),
            &schema.to_msgpack().expect("encode"),
        )
        .expect("edit in place");
    assert_eq!(
        at_view(&engine),
        Verdict::Broken,
        "a property edited at the same revision changed what the write was validated against"
    );
}

/// A label that had no schema when the write read it gains one: the write
/// was validated against nothing the new schema promises.
#[test]
fn a_schema_read_of_an_undeclared_label_is_broken_by_its_declaration() {
    use coordinode_core::schema::definition::LabelSchema;

    let (engine, _d) = engine();
    let read = schema_claim("Doc", ClaimPredicate::SchemaRead { revision: 0 });
    let no_points = BTreeMap::new();
    let view = engine.snapshot();
    assert_eq!(
        evaluate(&engine, &read, &[], &no_points, view).expect("evaluate"),
        Verdict::Holds
    );
    store_label_schema(&engine, &LabelSchema::new_node_id("Doc"));
    assert_eq!(
        evaluate(&engine, &read, &[], &no_points, view).expect("evaluate"),
        Verdict::Broken
    );
}

/// A schema change that lands below the attempt's view after its read (a
/// commit in flight when the view was taken) is a change the read missed:
/// asked from the first number the attempt could not have seen, it breaks
/// the read; asked from the view alone, it would not. A declaration of a
/// label read without a schema breaks the read either way, decided from the
/// current state.
#[test]
fn a_schema_read_is_asked_from_the_first_unseen_number() {
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};

    let (engine, _d) = engine();
    let mut schema = LabelSchema::new_node_id("Doc");
    store_label_schema(&engine, &schema);
    let read = schema_claim(
        "Doc",
        ClaimPredicate::SchemaRead {
            revision: schema.schema_revision,
        },
    );
    let no_points = BTreeMap::new();
    let unseen_from = engine.snapshot();
    schema.add_property(PropertyDef::new("title", PropertyType::String));
    engine
        .put(
            Partition::Schema,
            &body_key(&engine, "Doc", schema.schema_revision),
            &schema.to_msgpack().expect("encode"),
        )
        .expect("edit in place");
    let view = engine.snapshot();
    let decide = |unseen: u64| {
        Evaluation::new(&engine, &[], &no_points, view)
            .with_unseen_from(unseen)
            .decide(&read)
            .expect("decide")
    };
    assert_eq!(decide(view), Verdict::Holds, "the view alone misses it");
    assert_eq!(decide(unseen_from), Verdict::Broken);

    let undeclared = schema_claim("Fresh", ClaimPredicate::SchemaRead { revision: 0 });
    store_label_schema(&engine, &LabelSchema::new_node_id("Fresh"));
    assert_eq!(
        Evaluation::new(&engine, &[], &no_points, view)
            .decide(&undeclared)
            .expect("decide"),
        Verdict::Broken,
        "declared since it was read without a schema"
    );
}

/// A type with stored nodes gains no implied labels by an activation (only
/// the reconciliation of an implication change covers its nodes), but a type
/// already implying labels changes anything else over its stored nodes.
#[test]
fn an_activation_changing_what_a_typed_label_implies_is_refused() {
    use coordinode_core::graph::node::{NodeRecord, encode_node_key};
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};

    let (engine, _d) = engine();
    bind(&engine, "Base");
    let mut goal = LabelSchema::new_node_id("Goal");
    goal.set_implies(vec!["Base".to_string()]);
    store_label_schema(&engine, &goal);
    record_implication(&engine, "Base", "Goal");
    let record = NodeRecord::with_labels(ids(&engine, &["Goal"]));
    engine
        .put(
            Partition::Node,
            &encode_node_key(0, node(1)),
            &record.to_msgpack().expect("encode"),
        )
        .expect("node");
    let view = engine.snapshot();
    let staged = |schema: &LabelSchema| {
        let mut points = BTreeMap::new();
        points.insert(
            (
                Partition::Schema,
                body_key(&engine, "Goal", schema.schema_revision),
            ),
            Some(schema.to_msgpack().expect("encode")),
        );
        points
    };

    let mut same_implication = goal.clone();
    same_implication.schema_revision = goal.schema_revision + 1;
    same_implication.add_property(PropertyDef::new("note", PropertyType::String));
    let activation = schema_claim(
        "Goal",
        ClaimPredicate::SchemaActivated {
            revision: same_implication.schema_revision,
        },
    );
    assert_eq!(
        evaluate(&engine, &activation, &[], &staged(&same_implication), view).expect("evaluate"),
        Verdict::Holds,
        "the implication in force is kept"
    );

    let mut more = same_implication.clone();
    more.set_implies(vec!["Base".to_string(), "Extra".to_string()]);
    let mut with_record = staged(&more);
    with_record.extend([staged_implication(&engine, "Extra", "Goal")]);
    assert_eq!(
        evaluate(&engine, &activation, &[], &with_record, view).expect("evaluate"),
        Verdict::Broken,
        "node 1 would carry Extra without its lookup postings and index entries"
    );
}

/// What a type implies is derived from its definition, never stored, so an
/// activation of a type implying labels holds over nodes of other types; an
/// activation declaring a label auxiliary is refused by a stored node it
/// types, since an auxiliary label types none.
#[test]
fn an_activation_is_refused_only_by_a_node_its_kind_cannot_type() {
    use coordinode_core::graph::node::{NodeRecord, encode_node_key};
    use coordinode_core::schema::definition::LabelSchema;

    let (engine, _d) = engine();
    let mut middle = LabelSchema::new_node_id("Middle");
    middle.set_implies(vec!["Base".to_string()]);
    bind(&engine, "Base");
    store_label_schema(&engine, &middle);
    record_implication(&engine, "Base", "Middle");
    let mut top = LabelSchema::new_node_id("Top");
    top.set_implies(vec!["Middle".to_string()]);
    top.schema_revision = 1;
    let mut points = BTreeMap::new();
    points.insert(
        (Partition::Schema, body_key(&engine, "Top", 1)),
        Some(top.to_msgpack().expect("encode")),
    );
    points.extend([staged_implication(&engine, "Middle", "Top")]);
    let view = engine.snapshot();
    let put_node = |id: u64, labels: &[&str]| {
        let record = NodeRecord::with_labels(ids(&engine, labels));
        engine
            .put(
                Partition::Node,
                &encode_node_key(0, node(id)),
                &record.to_msgpack().expect("encode"),
            )
            .expect("node");
    };

    put_node(1, &["Middle"]);
    let activation = schema_claim("Top", ClaimPredicate::SchemaActivated { revision: 1 });
    assert_eq!(
        evaluate(&engine, &activation, &[], &points, view).expect("evaluate"),
        Verdict::Holds,
        "node 1 is of another type, carrying Base through it without storing it"
    );

    let mut tag = LabelSchema::new_node_id("Tag");
    tag.set_auxiliary();
    tag.schema_revision = 1;
    points.insert(
        (Partition::Schema, body_key(&engine, "Tag", 1)),
        Some(tag.to_msgpack().expect("encode")),
    );
    let auxiliary = schema_claim("Tag", ClaimPredicate::SchemaActivated { revision: 1 });
    put_node(2, &["Top", "Tag"]);
    assert_eq!(
        evaluate(&engine, &auxiliary, &[], &points, view).expect("evaluate"),
        Verdict::Holds,
        "node 2 carries Tag beside its type"
    );
    put_node(3, &["Tag"]);
    assert_eq!(
        evaluate(&engine, &auxiliary, &[], &points, view).expect("evaluate"),
        Verdict::Broken,
        "node 3 has Tag as its type"
    );
}

/// An activation answers for every stored node of its primary label: one that
/// breaks the new schema refuses it, nodes of other labels do not count, and
/// the schema it checks against is the one the attempt stages.
#[test]
fn an_activation_is_decided_by_the_stored_nodes_of_its_label() {
    use coordinode_core::graph::node::{NodeRecord, encode_node_key};
    use coordinode_core::schema::definition::{LabelSchema, SchemaMode};

    let (engine, _d) = engine();
    let mut staged_schema = LabelSchema::new_node_id("Doc");
    staged_schema.set_mode(SchemaMode::Strict);
    staged_schema.schema_revision = 2;
    let mut points = BTreeMap::new();
    points.insert(
        (
            Partition::Schema,
            body_key(&engine, "Doc", staged_schema.schema_revision),
        ),
        Some(staged_schema.to_msgpack().expect("encode")),
    );
    let activation = schema_claim("Doc", ClaimPredicate::SchemaActivated { revision: 2 });
    let decide_with = |engine: &StorageEngine, points: &BTreeMap<_, _>| {
        evaluate(engine, &activation, &[], points, engine.snapshot()).expect("evaluate")
    };

    // A node with no properties satisfies STRICT; one of another label with
    // an undeclared property is not this label's concern.
    let bare = NodeRecord::with_labels(ids(&engine, &["Doc"]));
    engine
        .put(
            Partition::Node,
            &encode_node_key(0, node(1)),
            &bare.to_msgpack().expect("encode"),
        )
        .expect("bare node");
    let mut other = NodeRecord::with_labels(ids(&engine, &["User", "Doc"]));
    other.set_extra("x", coordinode_core::graph::types::Value::Int(1));
    engine
        .put(
            Partition::Node,
            &encode_node_key(0, node(2)),
            &other.to_msgpack().expect("encode"),
        )
        .expect("node of another primary label");
    assert_eq!(decide_with(&engine, &points), Verdict::Holds);

    // An undeclared property on a node of the label breaks STRICT.
    let mut loose = NodeRecord::with_labels(ids(&engine, &["Doc"]));
    loose.set_extra("x", coordinode_core::graph::types::Value::Int(1));
    engine
        .put(
            Partition::Node,
            &encode_node_key(0, node(3)),
            &loose.to_msgpack().expect("encode"),
        )
        .expect("loose node");
    assert_eq!(decide_with(&engine, &points), Verdict::Broken);
}

/// A write under a schema carrying a candidate is held to the candidate:
/// only the attempt's own nodes of the label are read, a stored node that
/// breaks the candidate is the proof's concern, and a revision whose
/// candidate is gone holds nothing more.
#[test]
fn a_candidate_holds_only_the_nodes_the_attempt_writes() {
    use coordinode_core::graph::node::{NodeRecord, encode_node_key};
    use coordinode_core::index::identity::GenerationId;
    use coordinode_core::schema::definition::{LabelCandidate, LabelSchema, SchemaMode};

    let (engine, _d) = engine();
    let mut schema = LabelSchema::new_node_id("Doc");
    schema.set_mode(SchemaMode::Flexible);
    schema.set_candidate(LabelCandidate {
        properties: std::collections::BTreeMap::new(),
        mode: SchemaMode::Strict,
        implies: None,
        operation: GenerationId::from_raw(7),
    });
    store_label_schema(&engine, &schema);
    let claim = schema_claim(
        "Doc",
        ClaimPredicate::CandidateAdmits {
            revision: schema.schema_revision,
        },
    );
    let loose = |labels: Vec<&str>| {
        let mut record = NodeRecord::with_labels(ids(&engine, &labels));
        record.set_extra("x", coordinode_core::graph::types::Value::Int(1));
        record.to_msgpack().expect("encode")
    };

    // Stored before, breaking the candidate: the proof's to find, not this.
    engine
        .put(
            Partition::Node,
            &encode_node_key(0, node(1)),
            &loose(vec!["Doc"]),
        )
        .expect("stored node");
    assert_eq!(decide(&engine, &claim, &[]), Verdict::Holds);

    // Written by the attempt under another primary label: not held.
    let mut points = BTreeMap::new();
    points.insert(
        (Partition::Node, encode_node_key(0, node(2))),
        Some(loose(vec!["User", "Doc"])),
    );
    let decide_with = |points: &BTreeMap<_, _>| {
        evaluate(&engine, &claim, &[], points, engine.snapshot()).expect("evaluate")
    };
    assert_eq!(decide_with(&points), Verdict::Holds);

    // Written by the attempt under the label, breaking STRICT: refused,
    // naming the node.
    points.insert(
        (Partition::Node, encode_node_key(0, node(3))),
        Some(loose(vec!["Doc"])),
    );
    assert!(
        matches!(decide_with(&points), Verdict::Violates(ref v) if v.node == node(3)),
        "{:?}",
        decide_with(&points)
    );

    // The candidate activated or withdrawn at that revision: nothing more.
    schema.take_candidate();
    store_label_schema(&engine, &schema);
    assert_eq!(decide_with(&points), Verdict::Holds);
}

/// The record that `child` directly implies `parent`, as an attempt declaring
/// it stages it.
fn staged_implication(
    engine: &StorageEngine,
    parent: &str,
    child: &str,
) -> ((Partition, Vec<u8>), Option<Vec<u8>>) {
    let key = coordinode_core::schema::label_id::implied_by_key(
        bind(engine, parent),
        bind(engine, child),
    );
    ((Partition::Schema, key.to_vec()), Some(Vec::new()))
}

/// Record that `child` directly implies `parent`, as the definition's commit
/// does.
fn record_implication(engine: &StorageEngine, parent: &str, child: &str) -> Vec<u8> {
    let ((part, key), _) = staged_implication(engine, parent, child);
    engine.put(part, &key, b"").expect("record");
    key
}

/// A definition being published is held to every type recorded as implying
/// the label, unless the same attempt removes the record; a label is not
/// dropped from under one. What the types already satisfy is not asked again.
#[test]
fn a_published_definition_agrees_with_the_types_implying_it() {
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};

    let (engine, _d) = engine();
    let mut thing = LabelSchema::new_node_id("Thing");
    store_label_schema(&engine, &thing);
    let mut task = LabelSchema::new_node_id("Task");
    task.set_implies(vec!["Thing".to_string()]);
    store_label_schema(&engine, &task);
    let record = record_implication(&engine, "Thing", "Task");

    thing.schema_revision += 1;
    let revision = thing.schema_revision;
    let staged = |schema: &LabelSchema| {
        BTreeMap::from([(
            (
                Partition::Schema,
                body_key(&engine, &schema.name, schema.schema_revision),
            ),
            Some(schema.to_msgpack().expect("encode")),
        )])
    };
    let agrees = |revision: u64, points: &BTreeMap<_, _>| {
        implication::agrees(&engine, "Thing", revision, points, None).expect("decide")
    };
    assert_eq!(agrees(revision, &staged(&thing)), Verdict::Holds);

    thing.add_property(PropertyDef::new("due", PropertyType::Int));
    let mut points = staged(&thing);
    assert!(
        matches!(agrees(revision, &points), Verdict::Contradicts(why)
            if why.contains("Task") && why.contains("due"))
    );
    assert!(
        matches!(agrees(0, &BTreeMap::new()), Verdict::Contradicts(why) if why.contains("Task")),
        "dropped from under it"
    );
    // Of two revisions one attempt publishes, the one it leaves is judged.
    let mut fitting = LabelSchema::new_node_id("Thing");
    fitting.schema_revision = revision + 1;
    points.extend(staged(&fitting));
    let pointer = |revision| {
        let binding = coordinode_core::schema::label_id::LabelBinding {
            id: bind(&engine, "Thing"),
            revision,
            state: coordinode_core::schema::label_id::BindingState::Declared,
        };
        (
            (
                Partition::Schema,
                coordinode_core::schema::definition::encode_label_current_revision_key("Thing"),
            ),
            Some(binding.encode().to_vec()),
        )
    };
    points.extend([pointer(revision + 1)]);
    assert_eq!(agrees(revision, &points), Verdict::Holds, "replaced");
    assert_eq!(agrees(revision + 1, &points), Verdict::Holds);
    points.extend([pointer(revision)]);
    assert!(matches!(agrees(revision, &points), Verdict::Contradicts(_)));
    points.insert((Partition::Schema, record.clone()), None);
    assert_eq!(agrees(revision, &points), Verdict::Holds, "implied no more");
    assert_eq!(
        agrees(0, &BTreeMap::from([((Partition::Schema, record), None)])),
        Verdict::Holds
    );
}

/// A definition implying a label is published only with its record under the
/// identity the label's name has now: without one, or with the name retired,
/// the attempt is made again.
#[test]
fn a_published_implication_is_recorded_under_the_live_identity() {
    use coordinode_core::schema::definition::{LabelSchema, encode_label_current_revision_key};

    let (engine, _d) = engine();
    let thing = bind(&engine, "Thing");
    let task_id = bind(&engine, "Task");
    let mut task = LabelSchema::new_node_id("Task");
    task.set_implies(vec!["Thing".to_string()]);
    let body = (
        (
            Partition::Schema,
            body_key(&engine, "Task", task.schema_revision),
        ),
        Some(task.to_msgpack().expect("encode")),
    );
    let record = (
        (
            Partition::Schema,
            coordinode_core::schema::label_id::implied_by_key(thing, task_id).to_vec(),
        ),
        Some(Vec::new()),
    );
    let agrees = |points: &BTreeMap<_, _>| {
        implication::agrees(&engine, "Task", task.schema_revision, points, None).expect("decide")
    };
    assert_eq!(agrees(&BTreeMap::from([body.clone()])), Verdict::Broken);
    let mut points = BTreeMap::from([body, record]);
    assert_eq!(agrees(&points), Verdict::Holds);
    points.insert(
        (
            Partition::Schema,
            encode_label_current_revision_key("Thing"),
        ),
        None,
    );
    assert_eq!(agrees(&points), Verdict::Broken, "the name is unbound");
}

/// A record whose type has no definition is a commit not wholly applied: the
/// attempt is to be made again, never decided as if nothing implied the
/// label. A record that is none is reported.
#[test]
fn a_reverse_implication_without_its_definition_is_never_an_absence() {
    let (engine, _d) = engine();
    bind(&engine, "Thing");
    let key = record_implication(&engine, "Thing", "Unknown");
    let decide = || implication::agrees(&engine, "Thing", 0, &BTreeMap::new(), None);
    assert!(matches!(decide(), Err(StorageError::Conflict)));

    engine
        .put(Partition::Schema, &key[..key.len() - 1], b"")
        .expect("a torn record");
    assert!(matches!(decide(), Err(StorageError::Serialization(_))));
}

/// The set of types implying a label is unchanged only while no record of it
/// came, went or changed since the view, the empty set included; records of
/// another label are not its.
#[test]
fn a_set_of_implying_types_is_held_to_what_the_view_showed() {
    let (engine, _d) = engine();
    let thing = bind(&engine, "Thing");
    bind(&engine, "Task");
    bind(&engine, "Chore");
    bind(&engine, "Other");
    let unchanged = |view: u64| {
        implication::implying_types_unchanged(&engine, thing, view, view).expect("decide")
    };

    let empty = engine.snapshot();
    assert_eq!(unchanged(empty), Verdict::Holds);
    record_implication(&engine, "Other", "Task");
    assert_eq!(unchanged(empty), Verdict::Holds, "another label's");
    let first = record_implication(&engine, "Thing", "Task");
    assert_eq!(unchanged(empty), Verdict::Broken, "one came");

    let one = engine.snapshot();
    assert_eq!(unchanged(one), Verdict::Holds);
    let second = record_implication(&engine, "Thing", "Chore");
    assert_eq!(unchanged(one), Verdict::Broken, "another came");

    let two = engine.snapshot();
    engine
        .put(Partition::Schema, &first, &3u64.to_be_bytes())
        .expect("change");
    assert_eq!(unchanged(two), Verdict::Broken, "one changed state");

    let changed = engine.snapshot();
    engine.delete(Partition::Schema, &second).expect("delete");
    assert_eq!(unchanged(changed), Verdict::Broken, "one went");
}

/// The first definition of a name types implied before it was defined is
/// refused at its commit while a node of one of them, however far below, is
/// stored or written with it and would come to carry a label it does not
/// carry; not by a node of a type that carries the label on another way, nor
/// by one of a type beside. Bug prevented: only the nodes of the name itself
/// were looked for, and the others joined the label with no index entry.
#[test]
fn a_first_implication_is_held_to_the_nodes_of_the_types_below() {
    use coordinode_core::graph::node::{NodeRecord, encode_node_key};
    use coordinode_core::schema::definition::encode_label_current_revision_key;
    use coordinode_core::schema::label_id::{BindingState, LabelBinding};

    let (engine, _d) = engine();
    for (child, parents) in [
        ("Owner", &[] as &[&str]),
        ("Device", &["Asset"]),
        ("Phone", &["Device"]),
        ("Leased", &["Asset", "Owner"]),
        ("Task", &["Owner"]),
    ] {
        store_label_schema(&engine, &implying(child, parents, 1));
        for parent in parents {
            record_implication(&engine, parent, child);
        }
    }
    let asset = implying("Asset", &["Owner"], 1);
    let binding = LabelBinding {
        id: bind(&engine, "Asset"),
        revision: 1,
        state: BindingState::Declared,
    };
    let mut points = BTreeMap::from([
        (
            (Partition::Schema, body_key(&engine, "Asset", 1)),
            Some(asset.to_msgpack().expect("encode")),
        ),
        (
            (
                Partition::Schema,
                encode_label_current_revision_key("Asset"),
            ),
            Some(binding.encode().to_vec()),
        ),
        staged_implication(&engine, "Owner", "Asset"),
    ]);
    let claim = schema_claim("Asset", ClaimPredicate::SchemaActivated { revision: 1 });
    let decide = |points: &BTreeMap<_, _>| {
        evaluate(&engine, &claim, &[], points, engine.snapshot()).expect("evaluate")
    };
    let of_type = |name: &str| {
        NodeRecord::with_labels(ids(&engine, &[name]))
            .to_msgpack()
            .expect("encode")
    };

    assert_eq!(decide(&points), Verdict::Holds, "no node stored");
    for (at, beside) in ["Task", "Leased"].into_iter().enumerate() {
        engine
            .put(
                Partition::Node,
                &encode_node_key(0, node(at as u64 + 1)),
                &of_type(beside),
            )
            .expect("node");
        assert_eq!(decide(&points), Verdict::Holds, "a {beside} gains nothing");
    }
    for below in ["Device", "Phone"] {
        let key = encode_node_key(0, node(10));
        points.insert((Partition::Node, key.clone()), Some(of_type(below)));
        assert_eq!(
            decide(&points),
            Verdict::Broken,
            "a {below} written with it"
        );
        points.remove(&(Partition::Node, key.clone()));
        engine
            .put(Partition::Node, &key, &of_type(below))
            .expect("node");
        assert_eq!(decide(&points), Verdict::Broken, "a stored {below}");
        engine.delete(Partition::Node, &key).expect("delete");
        assert_eq!(decide(&points), Verdict::Holds, "the {below} is gone");
    }
}

/// What the types below a first definition imply is paid for before it is
/// gathered and let go of type by type: one that does not fit is the budget's
/// refusal, and a chain of types takes memory in proportion to its length.
/// Bug prevented: every type's whole closure was kept beside all the others,
/// out of the budget's sight.
#[test]
fn what_the_types_below_imply_is_paid_for_and_let_go() {
    use coordinode_core::budget::QueryBudget;
    use coordinode_core::schema::definition::encode_label_current_revision_key;
    use coordinode_core::schema::label_id::{BindingState, LabelBinding};

    // The peak of defining `Asset`, implied by the last of `chain` types, each
    // implying the one before it, the first of them `wide` others besides.
    let peak = |chain: usize, wide: usize, limit: u64| {
        let (engine, _d) = engine();
        store_label_schema(&engine, &implying("Owner", &[], 1));
        let others: Vec<String> = (0..wide).map(|at| format!("Other{at}")).collect();
        for other in &others {
            store_label_schema(&engine, &implying(other, &[], 1));
        }
        let mut below = "Asset".to_string();
        for at in 0..chain {
            let name = format!("Type{at}");
            let mut implies = vec![below.as_str()];
            if at == 0 {
                implies.extend(others.iter().map(String::as_str));
            }
            store_label_schema(&engine, &implying(&name, &implies, 1));
            record_implication(&engine, &below, &name);
            below = name;
        }
        let binding = LabelBinding {
            id: bind(&engine, "Asset"),
            revision: 1,
            state: BindingState::Declared,
        };
        let points = BTreeMap::from([
            (
                (Partition::Schema, body_key(&engine, "Asset", 1)),
                Some(
                    implying("Asset", &["Owner"], 1)
                        .to_msgpack()
                        .expect("encode"),
                ),
            ),
            (
                (
                    Partition::Schema,
                    encode_label_current_revision_key("Asset"),
                ),
                Some(binding.encode().to_vec()),
            ),
            staged_implication(&engine, "Owner", "Asset"),
        ]);
        let claim = schema_claim("Asset", ClaimPredicate::SchemaActivated { revision: 1 });
        let budget = QueryBudget::new(limit);
        let verdict = Evaluation::new(&engine, &[], &points, engine.snapshot())
            .with_budget(Some(&budget))
            .decide(&claim);
        assert_eq!(budget.memory_used(), 0, "all of it is given back");
        verdict.map(|verdict| {
            assert_eq!(verdict, Verdict::Holds, "no node is stored");
            budget.memory_peak()
        })
    };

    let [alone, wide] = [0, 400].map(|others| peak(1, others, u64::MAX).expect("decide"));
    let held = (400 * size_of::<coordinode_core::schema::label_id::LabelId>()) as u64;
    assert!(wide >= alone + held, "{alone} and then {wide}");
    let refused = peak(1, 400, alone + held);
    assert!(
        matches!(&refused, Err(StorageError::Budget(_))),
        "{refused:?}"
    );
    let [short, long] = [40, 160].map(|types| peak(types, 0, u64::MAX).expect("decide"));
    assert!(long < 6 * short, "{short} for 40 types and {long} for 160");
}

/// `name` implying `implies`, at `revision`.
fn implying(
    name: &str,
    implies: &[&str],
    revision: u64,
) -> coordinode_core::schema::definition::LabelSchema {
    let mut schema = coordinode_core::schema::definition::LabelSchema::new_node_id(name);
    schema.set_implies(implies.iter().map(ToString::to_string).collect());
    schema.schema_revision = revision;
    schema
}

/// What an attempt making `A` imply `B` stages, and states having searched
/// for a cycle through the labels `read` as the store holds them now. The
/// claim on `read[n]` is the one at `n + 1`.
fn searched(
    engine: &StorageEngine,
    read: &[&str],
) -> (crate::engine::transaction::WriteBuffer, ClaimSet) {
    use coordinode_core::schema::definition::encode_label_current_revision_key;
    use coordinode_core::schema::label_id::{BindingState, LabelBinding};

    let claim = |label: &str, predicate| {
        Claim::new(
            ClaimScope::LabelSchema {
                namespace: engine.namespace(),
                label: label.to_string(),
            },
            predicate,
            GEN,
        )
    };
    let published = implying("A", &["B"], 1);
    let binding = LabelBinding {
        id: bind(engine, "A"),
        revision: 1,
        state: BindingState::Declared,
    };
    let points = BTreeMap::from([
        (
            (Partition::Schema, body_key(engine, "A", 1)),
            Some(published.to_msgpack().expect("encode")),
        ),
        (
            (Partition::Schema, encode_label_current_revision_key("A")),
            Some(binding.encode().to_vec()),
        ),
    ]);
    let mut claims = ClaimSet::new();
    claims.insert(claim(
        "A",
        ClaimPredicate::CandidatePublished { revision: 1 },
    ));
    for label in read {
        let binding = current_binding(engine, label, &BTreeMap::new()).expect("binding");
        claims.insert(claim(
            label,
            ClaimPredicate::ImplicationsRead {
                id: binding.and_then(|b| b.live_id()),
                revision: binding.map_or(0, |b| b.declared_revision()),
            },
        ));
    }
    (points, claims)
}

/// While no definition a search for a cycle read has changed, each is asked
/// once whether it was written since and none is read; once some have, all of
/// them are gone through once, however many of the search's claims find
/// theirs changed.
#[test]
fn a_changed_search_for_a_cycle_is_made_again_once() {
    use coordinode_core::schema::definition::LABEL_SCHEMA_KEY_PREFIX;

    let (engine, _d) = engine();
    store_label_schema(&engine, &implying("B", &["C"], 1));
    store_label_schema(&engine, &implying("C", &[], 1));
    let bodies_at = |revision| ["B", "C"].map(|name| body_key(&engine, name, revision));
    // The trace shows a key asked about its last write as it does one read:
    // a body that does not decode tells the two apart.
    for body in bodies_at(1) {
        engine
            .put(Partition::Schema, &body, &[0xc1])
            .expect("a torn body");
    }
    let (points, claims) = searched(&engine, &["B", "C"]);
    let view = engine.snapshot();
    let definitions_looked_up = || {
        let evaluation = Evaluation::new(&engine, &[], &points, view).with_claims(&claims);
        engine.trace_catalog();
        for claim in &claims.claims()[1..] {
            assert_eq!(evaluation.decide(claim).expect("decide"), Verdict::Holds);
        }
        engine
            .take_catalog_trace()
            .lookups
            .into_iter()
            .filter(|key| key.starts_with(LABEL_SCHEMA_KEY_PREFIX))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        definitions_looked_up(),
        bodies_at(1),
        "each asked about its last write, by its own claim"
    );
    store_label_schema(&engine, &implying("B", &["C"], 2));
    store_label_schema(&engine, &implying("C", &[], 2));
    assert_eq!(
        definitions_looked_up(),
        bodies_at(2),
        "each read once, for both claims together"
    );
}

/// A changed definition is refused for the cycle it closes with what the
/// attempt publishes, for leading to a label the attempt has no claim on, and
/// for being of another label than the one read; whatever else it became
/// stops nothing, the same revision rewritten in place included.
#[test]
fn a_search_for_a_cycle_rests_on_what_the_labels_read_became() {
    use coordinode_core::schema::definition::{
        PropertyDef, PropertyType, encode_label_current_revision_key,
    };
    use coordinode_core::schema::label_id::{BindingState, LabelBinding};

    // The verdict on `C`, or on `New` that has no identity yet, after `change`.
    let after = |label: usize, change: &dyn Fn(&StorageEngine)| {
        let (engine, _d) = engine();
        store_label_schema(&engine, &implying("B", &["C", "New"], 1));
        store_label_schema(&engine, &implying("C", &[], 1));
        let (points, claims) = searched(&engine, &["B", "C", "New"]);
        let view = engine.snapshot();
        change(&engine);
        let evaluation = Evaluation::new(&engine, &[], &points, view).with_claims(&claims);
        evaluation.decide(&claims.claims()[label]).expect("decide")
    };
    let [c, new] = [2, 3];
    let closes = |verdict: Verdict| {
        assert!(
            matches!(&verdict, Verdict::Contradicts(why)
                if why.contains(":A") && why.contains("implies itself")),
            "{verdict:?}"
        );
    };

    let mut wider = implying("C", &[], 1);
    wider.add_property(PropertyDef::new("note", PropertyType::String));
    assert_eq!(after(c, &|e| store_label_schema(e, &wider)), Verdict::Holds);
    closes(after(c, &|e| {
        store_label_schema(e, &implying("C", &["A"], 1));
    }));
    closes(after(c, &|e| {
        store_label_schema(e, &implying("C", &["A"], 2));
    }));
    assert_eq!(
        after(c, &|e| store_label_schema(
            e,
            &implying("C", &["Unread"], 2)
        )),
        Verdict::Broken,
        "a label nothing keeps from changing"
    );
    let replaced = |e: &StorageEngine| {
        let other = LabelBinding {
            id: bind(e, "Other"),
            revision: 0,
            state: BindingState::Implicit,
        };
        e.put(
            Partition::Schema,
            &encode_label_current_revision_key("C"),
            &other.encode(),
        )
        .expect("bind");
    };
    assert_eq!(after(c, &replaced), Verdict::Broken, "another label");

    let bound = |e: &StorageEngine| {
        bind(e, "New");
    };
    assert_eq!(after(new, &bound), Verdict::Holds, "first used");
    assert_eq!(
        after(new, &|e| store_label_schema(e, &implying("New", &[], 1))),
        Verdict::Holds
    );
    closes(after(new, &|e| {
        store_label_schema(e, &implying("New", &["A"], 1));
    }));
}

/// The search made again takes its memory from the attempt's budget, and one
/// that does not fit is that refusal, no verdict. An evaluation that was not
/// given the attempt's claims refuses the change.
#[test]
fn a_search_for_a_cycle_made_again_is_paid_for() {
    use coordinode_core::budget::QueryBudget;

    let (engine, _d) = engine();
    store_label_schema(&engine, &implying("B", &[], 1));
    let (points, claims) = searched(&engine, &["B"]);
    let view = engine.snapshot();
    store_label_schema(&engine, &implying("B", &[], 2));
    let claim = &claims.claims()[1];

    let narrow = QueryBudget::new(8);
    let refused = Evaluation::new(&engine, &[], &points, view)
        .with_claims(&claims)
        .with_budget(Some(&narrow))
        .decide(claim);
    assert!(
        matches!(&refused, Err(StorageError::Budget(_))),
        "{refused:?}"
    );
    let enough = QueryBudget::new(1 << 20);
    let held = Evaluation::new(&engine, &[], &points, view)
        .with_claims(&claims)
        .with_budget(Some(&enough))
        .decide(claim);
    assert_eq!(held.expect("decide"), Verdict::Holds);
    assert!(enough.memory_peak() > 0);
    assert_eq!(enough.memory_used(), 0, "all of it is given back");

    let alone = evaluate(&engine, claim, &[], &points, view);
    assert_eq!(alone.expect("decide"), Verdict::Broken);
}

/// A node the attempt writes answered to the definition read and to its
/// candidate: the candidate settling asks nothing more of it, any further
/// change refuses the attempt, and so does one rewritten in place before it
/// settled, whose candidate the node never answered to. One of another label
/// is not asked about.
#[test]
fn a_node_written_beside_a_search_for_a_cycle_keeps_its_definition() {
    use coordinode_core::graph::node::{NodeRecord, encode_node_key};
    use coordinode_core::index::identity::GenerationId;
    use coordinode_core::schema::definition::{
        LabelCandidate, PropertyDef, PropertyType, SchemaMode,
    };

    let due = || PropertyDef::new("due", PropertyType::Int).not_null();
    let mut read = implying("B", &[], 1);
    read.set_candidate(LabelCandidate {
        properties: read.properties.clone(),
        mode: SchemaMode::Validated,
        implies: None,
        operation: GenerationId::from_raw(7),
    });
    let mut withdrawn = read.clone();
    withdrawn.take_candidate();
    withdrawn.schema_revision = 2;
    let mut activated = read.clone();
    assert!(activated.activate_candidate());
    activated.schema_revision = 2;
    let mut further = activated.clone();
    further.add_property(due());
    further.schema_revision = 3;

    // The same revision with another candidate, and that one put in force.
    let mut rewritten = read.clone();
    let mut other = read.candidate().expect("a candidate").clone();
    other.properties.insert("due".into(), due());
    rewritten.set_candidate(other);
    let mut other_activated = rewritten.clone();
    assert!(other_activated.activate_candidate());
    other_activated.schema_revision = 2;

    let after_all = |became: &[&coordinode_core::schema::definition::LabelSchema],
                     written: &str| {
        let (engine, _d) = engine();
        store_label_schema(&engine, &read);
        let (mut points, claims) = searched(&engine, &["B"]);
        let record = NodeRecord::with_labels(ids(&engine, &[written]));
        points.insert(
            (Partition::Node, encode_node_key(0, node(1))),
            Some(record.to_msgpack().expect("encode")),
        );
        let view = engine.snapshot();
        for became in became {
            store_label_schema(&engine, became);
        }
        Evaluation::new(&engine, &[], &points, view)
            .with_claims(&claims)
            .decide(&claims.claims()[1])
            .expect("decide")
    };
    let after = |became, written| after_all(&[became], written);
    assert_eq!(after(&withdrawn, "B"), Verdict::Holds);
    assert_eq!(after(&activated, "B"), Verdict::Holds);
    assert_eq!(after(&further, "B"), Verdict::Broken);
    assert_eq!(after(&further, "A"), Verdict::Broken, "A comes to imply B");
    assert_eq!(after(&further, "User"), Verdict::Holds);

    let substituted = [&rewritten, &other_activated];
    assert_eq!(after_all(&substituted, "B"), Verdict::Broken);
    assert_eq!(after_all(&substituted, "User"), Verdict::Holds);
}

/// What tells whether the attempt writes a node under a changed label takes
/// the labels of the nodes alone: a large property costs nothing, and one
/// that could not even be decoded is not met. The definitions compared for
/// such a node are paid for before they are decoded, and a budget too narrow
/// for them is that refusal.
/// Bug prevented: every node of the batch was decoded whole, outside the
/// memory limit of the restore, for each definition that changed.
#[test]
fn a_node_beside_a_search_for_a_cycle_costs_its_labels_alone() {
    use coordinode_core::budget::QueryBudget;
    use coordinode_core::graph::node::{NodeRecord, encode_node_key};
    use coordinode_core::graph::types::Value;
    use coordinode_core::index::identity::GenerationId;
    use coordinode_core::schema::definition::{
        LabelCandidate, PropertyDef, PropertyType, SchemaMode,
    };

    const NAME: usize = 1 << 10;
    const PROPERTY: usize = 1 << 20;
    let mut read = implying("B", &[], 1);
    read.add_property(PropertyDef::new("x".repeat(NAME), PropertyType::String));
    read.set_candidate(LabelCandidate {
        properties: read.properties.clone(),
        mode: SchemaMode::Validated,
        implies: None,
        operation: GenerationId::from_raw(7),
    });
    let mut activated = read.clone();
    assert!(activated.activate_candidate());
    activated.schema_revision = 2;

    // The verdict and the most it took within `limit`, `kept` bytes of the
    // record of a node of `written` being there.
    let decided = |written: &str, property: usize, kept: usize, limit: u64| {
        let (engine, _d) = engine();
        store_label_schema(&engine, &read);
        let (mut points, claims) = searched(&engine, &["B"]);
        let mut record = NodeRecord::with_labels(ids(&engine, &[written]));
        record.set(1, Value::String("y".repeat(property)));
        let mut bytes = record.to_msgpack().expect("encode");
        bytes.truncate(kept);
        points.insert((Partition::Node, encode_node_key(0, node(1))), Some(bytes));
        let view = engine.snapshot();
        store_label_schema(&engine, &activated);
        let budget = QueryBudget::new(limit);
        let verdict = Evaluation::new(&engine, &[], &points, view)
            .with_claims(&claims)
            .with_budget(Some(&budget))
            .decide(&claims.claims()[1]);
        assert_eq!(budget.memory_used(), 0, "all of it is given back");
        (verdict, budget.memory_peak())
    };
    let whole = usize::MAX;
    let (small, peak) = decided("B", 1, whole, u64::MAX);
    assert_eq!(small.expect("decide"), Verdict::Holds);
    let (large, over_large) = decided("B", PROPERTY, whole, u64::MAX);
    assert_eq!(large.expect("decide"), Verdict::Holds);
    assert_eq!(over_large, peak, "the property is not paid for");
    let (torn, _) = decided("B", PROPERTY, 64, u64::MAX);
    assert_eq!(torn.expect("decide"), Verdict::Holds, "nor read");

    // The candidate read is a claim of its own, decided after: over a node of
    // another label it reads no more, over one of the label it still does.
    let held_to_the_candidate = |written: &str| {
        let (engine, _d) = engine();
        store_label_schema(&engine, &read);
        let (mut points, claims) = searched(&engine, &["B"]);
        let mut record = NodeRecord::with_labels(ids(&engine, &[written]));
        record.set(1, Value::String("y".repeat(PROPERTY)));
        let mut bytes = record.to_msgpack().expect("encode");
        bytes.truncate(64);
        points.insert((Partition::Node, encode_node_key(0, node(1))), Some(bytes));
        let view = engine.snapshot();
        store_label_schema(&engine, &activated);
        let evaluation = Evaluation::new(&engine, &[], &points, view).with_claims(&claims);
        let searched = evaluation.decide(&claims.claims()[1]);
        assert_eq!(searched.expect("decide"), Verdict::Holds);
        evaluation.decide(&schema_claim(
            "B",
            ClaimPredicate::CandidateAdmits { revision: 1 },
        ))
    };
    let other = held_to_the_candidate("User");
    assert_eq!(other.expect("decide"), Verdict::Holds);
    let carrier = held_to_the_candidate("B");
    assert!(
        matches!(&carrier, Err(StorageError::Serialization(_))),
        "{carrier:?}"
    );

    // Wide enough for all but the definitions, which only a node of the label
    // has compared.
    let (other, without) = decided("User", 1, whole, u64::MAX);
    assert_eq!(other.expect("decide"), Verdict::Holds);
    assert!(without + (2 * NAME as u64) < peak, "{without} of {peak}");
    let limit = without + NAME as u64;
    let (other, _) = decided("User", 1, whole, limit);
    assert_eq!(other.expect("decide"), Verdict::Holds);
    let (refused, _) = decided("B", 1, whole, limit);
    assert!(
        matches!(&refused, Err(StorageError::Budget(_))),
        "{refused:?}"
    );
}

/// Removing a label's schema admits every node, whatever they hold.
#[test]
fn removing_a_schema_admits_every_node() {
    let (engine, _d) = engine();
    let removal = schema_claim("Doc", ClaimPredicate::SchemaActivated { revision: 0 });
    assert_eq!(decide(&engine, &removal, &[]), Verdict::Holds);
}

/// What this evaluator is not given evidence for, it refuses to decide, and
/// the caller must not read that as a pass.
#[test]
fn a_claim_without_evidence_here_is_undecidable_not_satisfied() {
    let (engine, _d) = engine();

    // A predicate over a scope it was never defined for: an endpoint
    // predicate carries nothing about a storage row, and the pairing has no
    // meaning to decide either way.
    let mismatched = Claim::new(
        ClaimScope::Record(b"node:00:0000002a".to_vec()),
        ClaimPredicate::EndpointAlive,
        GEN,
    );
    assert_eq!(
        decide(&engine, &mismatched, &[]),
        Verdict::Undecidable,
        "an overlap with no evidence behind it is not a pass"
    );

    // A temporal type's bound holds over valid time; a count at one instant
    // decides nothing about it.
    define(&engine, "HELD", false, true);
    engine
        .merge(
            Partition::Adj,
            &encode_adj_key_forward("HELD", node(1)),
            &encode_add(2),
        )
        .expect("merge");
    let temporal = counted(
        1,
        "HELD",
        Direction::Outgoing,
        CardinalityMeasure::EdgeInstances,
        CardinalityBound::AtMostOne,
    );
    assert_eq!(decide(&engine, &temporal, &[]), Verdict::Undecidable);

    // A discriminated pair adjacent with no identity behind it is evidence
    // missing, not a count of zero that would admit anything.
    define(&engine, "KNOWS", true, false);
    engine
        .merge(
            Partition::Adj,
            &encode_adj_key_forward("KNOWS", node(1)),
            &encode_add(2),
        )
        .expect("merge");
    for measure in [
        CardinalityMeasure::EdgeInstances,
        CardinalityMeasure::DistinctNeighbours,
    ] {
        let orphan = counted(
            1,
            "KNOWS",
            Direction::Outgoing,
            measure,
            CardinalityBound::AtLeastOne,
        );
        assert_eq!(decide(&engine, &orphan, &[]), Verdict::Undecidable);
    }
}

/// An ordinary edge with no properties is an instance: a single-edge pair is
/// counted from its adjacency, not from a property row it does not have.
#[test]
fn a_property_less_single_edge_is_an_instance() {
    let (engine, _d) = engine();
    define(&engine, "OWNS", false, false);
    engine
        .merge(
            Partition::Adj,
            &encode_adj_key_forward("OWNS", node(1)),
            &encode_add(2),
        )
        .expect("merge");
    for measure in [
        CardinalityMeasure::EdgeInstances,
        CardinalityMeasure::DistinctNeighbours,
    ] {
        let exactly_one = counted(
            1,
            "OWNS",
            Direction::Outgoing,
            measure,
            CardinalityBound::ExactlyOne,
        );
        assert_eq!(
            decide(&engine, &exactly_one, &[]),
            Verdict::Holds,
            "{measure:?}"
        );
    }
}

/// The incoming side is counted like the outgoing one: from the target's
/// reverse adjacency to each source, and through each source's pair entries
/// for the identities.
#[test]
fn an_incoming_scope_counts_both_measures() {
    let (engine, _d) = engine();
    define(&engine, "KNOWS", true, false);
    let reverse = encode_adj_key_reverse("KNOWS", node(9));
    for source in [1u64, 2] {
        engine
            .merge(Partition::Adj, &reverse, &encode_add(source))
            .expect("merge");
    }
    for (source, disc) in [(1u64, b"work".as_slice()), (1, b"golf"), (2, b"work")] {
        engine
            .put(
                Partition::EdgeProp,
                &instance_key("KNOWS", source, 9, disc),
                b"props",
            )
            .expect("put");
    }
    let incoming = |measure, bound| counted(9, "KNOWS", Direction::Incoming, measure, bound);
    assert_eq!(
        decide(
            &engine,
            &incoming(
                CardinalityMeasure::DistinctNeighbours,
                CardinalityBound::AtMostOne
            ),
            &[]
        ),
        Verdict::Broken,
        "two sources"
    );
    assert_eq!(
        decide(
            &engine,
            &incoming(
                CardinalityMeasure::EdgeInstances,
                CardinalityBound::AtLeastOne
            ),
            &[]
        ),
        Verdict::Holds
    );
    // Three identities: at most one fails on instances as well.
    assert_eq!(
        decide(
            &engine,
            &incoming(
                CardinalityMeasure::EdgeInstances,
                CardinalityBound::AtMostOne
            ),
            &[]
        ),
        Verdict::Broken
    );
}

/// The two measures count different things on the same adjacency: two
/// discriminated instances to one neighbour are two identities and one
/// neighbour, and a claim for one must not be answered with the other's
/// number.
#[test]
fn the_two_measures_count_different_things_on_one_adjacency() {
    let (engine, _d) = engine();
    define(&engine, "KNOWS", true, false);
    let adj = encode_adj_key_forward("KNOWS", node(1));
    engine
        .merge(Partition::Adj, &adj, &encode_add(2))
        .expect("merge");

    // Two discriminated entries for the one pair: two logical identities.
    for disc in [b"work".as_slice(), b"clge"] {
        engine
            .put(
                Partition::EdgeProp,
                &instance_key("KNOWS", 1, 2, disc),
                b"props",
            )
            .expect("put");
    }

    let neighbours = counted(
        1,
        "KNOWS",
        Direction::Outgoing,
        CardinalityMeasure::DistinctNeighbours,
        CardinalityBound::AtMostOne,
    );
    let instances = counted(
        1,
        "KNOWS",
        Direction::Outgoing,
        CardinalityMeasure::EdgeInstances,
        CardinalityBound::AtMostOne,
    );

    assert_eq!(
        decide(&engine, &neighbours, &[]),
        Verdict::Holds,
        "one neighbour satisfies at-most-one distinct neighbours"
    );
    assert_eq!(
        decide(&engine, &instances, &[]),
        Verdict::Broken,
        "the same adjacency holds two identities and violates at-most-one instances"
    );
}

/// An instance bound is decided against the post-state the attempt would
/// leave, so the entries it stages count and the ones it tombstones do not.
/// Counting only what is committed would admit the instance that breaks the
/// bound and refuse the deletion that repairs it.
#[test]
fn an_instance_bound_counts_the_attempts_own_entries() {
    let (engine, _d) = engine();
    define(&engine, "KNOWS", true, false);
    let adj = encode_adj_key_forward("KNOWS", node(1));
    engine
        .merge(Partition::Adj, &adj, &encode_add(2))
        .expect("merge");

    let entry = |disc: &[u8]| instance_key("KNOWS", 1, 2, disc);

    let committed = entry(b"work");
    engine
        .put(Partition::EdgeProp, &committed, b"props")
        .expect("put");

    let at_most_one = counted(
        1,
        "KNOWS",
        Direction::Outgoing,
        CardinalityMeasure::EdgeInstances,
        CardinalityBound::AtMostOne,
    );
    assert_eq!(decide(&engine, &at_most_one, &[]), Verdict::Holds);

    // The attempt stages a second identity: the bound it claims is broken by
    // its own post-state, not by anything committed.
    let mut adding = BTreeMap::new();
    adding.insert(
        (Partition::EdgeProp, entry(b"college")),
        Some(b"props".to_vec()),
    );
    assert_eq!(
        evaluate(&engine, &at_most_one, &[], &adding, engine.snapshot()).expect("evaluate"),
        Verdict::Broken,
        "the instance this attempt adds is part of what the bound counts"
    );

    // And the reverse: with two committed identities, the attempt that
    // removes one leaves a post-state the bound admits.
    let second = entry(b"college");
    engine
        .put(Partition::EdgeProp, &second, b"props")
        .expect("put");
    assert_eq!(decide(&engine, &at_most_one, &[]), Verdict::Broken);

    let mut removing = BTreeMap::new();
    removing.insert((Partition::EdgeProp, second), None);
    assert_eq!(
        evaluate(&engine, &at_most_one, &[], &removing, engine.snapshot()).expect("evaluate"),
        Verdict::Holds,
        "the entry this attempt tombstones is not one the bound still counts"
    );
}

/// A staged removal that does not name this scope's key leaves it alone.
#[test]
fn staged_writes_for_another_scope_are_ignored() {
    let (engine, _d) = engine();
    let mine = encode_adj_key_forward("OWNS", node(1));
    engine
        .merge(Partition::Adj, &mine, &encode_add(2))
        .expect("merge");

    let other = encode_adj_key_forward("OWNS", node(99));
    let staged = vec![(other, AdjOp::Remove(2))];

    assert_eq!(
        decide(&engine, &bound(1, CardinalityBound::AtLeastOne), &staged),
        Verdict::Holds,
        "another scope's staged removal is not this scope's"
    );
    let _ = encode_remove(0);
}

mod unique_while_building {
    use super::*;
    use coordinode_core::graph::node::{NodeRecord, encode_node_key};
    use coordinode_core::graph::types::Value;
    use coordinode_core::index::derive::{IndexInterpretation, KEY_CODEC, PropertyRef, tuples};
    use coordinode_core::index::identity::GenerationId;
    use coordinode_core::txn::invariant::UncoveredSource;

    const SHARD: u16 = 1;
    const EMAIL: u32 = 7;

    fn interpretation() -> IndexInterpretation {
        IndexInterpretation {
            codec: KEY_CODEC,
            generation: GenerationId::from_raw(3),
            unique: true,
            sparse: false,
            properties: vec![PropertyRef {
                field: Some(EMAIL),
                name: "email".into(),
            }],
            filter: None,
        }
    }

    fn email(v: &str) -> Value {
        Value::String(v.into())
    }

    fn record(engine: &StorageEngine, label: &str, value: Value) -> Vec<u8> {
        let mut record = NodeRecord::new(bind(engine, label));
        record.set(EMAIL, value);
        record.to_msgpack().expect("encode")
    }

    fn store(engine: &StorageEngine, id: u64, label: &str, value: Value) {
        engine
            .put(
                Partition::Node,
                &encode_node_key(SHARD, node(id)),
                &record(engine, label, value),
            )
            .expect("put node");
    }

    fn claim(claimant: u64, value: Value, covered: Option<u64>, limit: u64) -> Claim {
        let interpretation = interpretation();
        let tuple = tuples(&[value])
            .expect("one combination")
            .pop()
            .expect("one tuple");
        Claim::new(
            ClaimScope::UniqueValue {
                generation: interpretation.generation,
                tuple,
            },
            ClaimPredicate::UniqueHolder {
                node: node(claimant),
                uncovered: Some(std::sync::Arc::new(UncoveredSource {
                    shard_id: SHARD,
                    label: "User".into(),
                    interpretation,
                    covered_through: covered.map(|id| encode_node_key(SHARD, node(id))),
                    read_limit: limit,
                })),
                timeline: None,
            },
            GEN,
        )
    }

    fn decide_with(
        engine: &StorageEngine,
        claim: &Claim,
        points: &BTreeMap<(Partition, Vec<u8>), Option<Vec<u8>>>,
        deltas: &[(Vec<u8>, Vec<u8>)],
    ) -> Verdict {
        Evaluation::new(engine, &[], points, engine.snapshot())
            .with_node_deltas(deltas)
            .decide(claim)
            .expect("decide")
    }

    /// A stored node the build has not reached holds the value: the claim is
    /// refused naming it and the values it holds, although no entry exists.
    #[test]
    fn a_value_an_unreached_node_holds_is_held_by_it() {
        let (engine, _d) = engine();
        store(&engine, 1, "User", email("a@x"));

        assert_eq!(
            decide(&engine, &claim(2, email("a@x"), None, 1_000), &[]),
            Verdict::HeldBy {
                holder: node(1),
                values: vec![email("a@x")],
            }
        );
    }

    /// A free value holds; the claimant's own node, a node of another label
    /// and a node the build already covered do not count.
    #[test]
    fn the_claimant_other_labels_and_covered_nodes_do_not_hold() {
        let (engine, _d) = engine();
        store(&engine, 1, "User", email("a@x"));
        store(&engine, 3, "Admin", email("c@x"));

        for (claimant, value, covered) in [
            (2, "b@x", None),
            (1, "a@x", None),
            (2, "c@x", None),
            // Node 1 holds it, but its entry is the build's to commit, and
            // the attempt meets that entry on the key both write.
            (2, "a@x", Some(1)),
        ] {
            assert_eq!(
                decide(&engine, &claim(claimant, email(value), covered, 1_000), &[]),
                Verdict::Holds,
                "{claimant} taking {value} covered through {covered:?}"
            );
        }
    }

    /// While the index is being built, a stored version of a temporal node
    /// holds its value over its own valid time only: a version taking it
    /// from where that one ends is admitted, one overlapping it is refused,
    /// and a version that is a deletion holds nothing.
    #[test]
    fn a_stored_version_holds_its_value_over_its_valid_time_only() {
        use coordinode_core::graph::node::encode_temporal_node_key;
        use coordinode_core::txn::invariant::OwnerTimeline;
        const VALID_TO: u32 = 90;
        const DELETED: u32 = 91;
        let (engine, _d) = engine();
        let version = |value: Value, valid_to: Option<i64>, deleted: bool| {
            let mut record = NodeRecord::new(bind(&engine, "User"));
            record.set(EMAIL, value);
            if let Some(end) = valid_to {
                record.set(VALID_TO, Value::Int(end));
            }
            if deleted {
                record.set(DELETED, Value::Bool(true));
            }
            record.to_msgpack().expect("encode")
        };
        engine
            .put(
                Partition::NodeHistory,
                &encode_temporal_node_key(SHARD, node(1), 10),
                &version(email("a@x"), Some(20), false),
            )
            .expect("held over [10, 20)");
        engine
            .put(
                Partition::NodeHistory,
                &encode_temporal_node_key(SHARD, node(3), 10),
                &version(email("gone@x"), None, true),
            )
            .expect("a deletion");
        let timed = |claimant: u64, value: Value| {
            let mut claim = claim(claimant, value, None, 1_000);
            if let ClaimPredicate::UniqueHolder { timeline, .. } = &mut claim.predicate {
                *timeline = Some(OwnerTimeline {
                    shard_id: SHARD,
                    valid_to: Some(VALID_TO),
                    deleted: Some(DELETED),
                });
            }
            claim
        };
        let taking = |valid_from: i64, value: Value| {
            let mut points = BTreeMap::new();
            points.insert(
                (
                    Partition::NodeHistory,
                    encode_temporal_node_key(SHARD, node(2), valid_from),
                ),
                Some(version(value, None, false)),
            );
            points
        };

        assert_eq!(
            decide_with(
                &engine,
                &timed(2, email("a@x")),
                &taking(20, email("a@x")),
                &[]
            ),
            Verdict::Holds,
            "from where the stored version ends"
        );
        assert!(
            matches!(
                decide_with(&engine, &timed(2, email("a@x")), &taking(19, email("a@x")), &[]),
                Verdict::HeldBy { holder, .. } if holder == node(1)
            ),
            "one instant of overlap"
        );
        assert_eq!(
            decide_with(
                &engine,
                &timed(2, email("gone@x")),
                &taking(0, email("gone@x")),
                &[]
            ),
            Verdict::Holds,
            "a deletion holds nothing"
        );
    }

    /// A list is indexed by each element, so a stored list holding the value
    /// holds it.
    #[test]
    fn an_element_of_a_stored_list_is_held() {
        let (engine, _d) = engine();
        store(
            &engine,
            1,
            "User",
            Value::Array(vec![email("x"), email("y")]),
        );

        assert!(matches!(
            decide(&engine, &claim(2, email("y"), None, 1_000), &[]),
            Verdict::HeldBy { holder, .. } if holder == node(1)
        ));
    }

    /// Rows the attempt deletes or rewrites are judged as it leaves them, and
    /// rows it changes through document deltas are left to the entries it
    /// maintained for them, not to their committed bytes.
    #[test]
    fn rows_the_attempt_changes_are_judged_by_its_post_state() {
        let (engine, _d) = engine();
        store(&engine, 1, "User", email("a@x"));
        store(&engine, 3, "User", email("c@x"));
        store(&engine, 5, "User", email("e@x"));
        let mut points = BTreeMap::new();
        points.insert((Partition::Node, encode_node_key(SHARD, node(1))), None);
        points.insert(
            (Partition::Node, encode_node_key(SHARD, node(3))),
            Some(record(&engine, "User", email("d@x"))),
        );
        let deltas = vec![(encode_node_key(SHARD, node(5)), Vec::new())];

        for value in ["a@x", "c@x", "e@x"] {
            assert_eq!(
                decide_with(
                    &engine,
                    &claim(9, email(value), None, 1_000),
                    &points,
                    &deltas
                ),
                Verdict::Holds,
                "{value}"
            );
        }
        assert!(matches!(
            decide_with(&engine, &claim(9, email("d@x"), None, 1_000), &points, &deltas),
            Verdict::HeldBy { holder, .. } if holder == node(3)
        ));
    }

    /// A temporal node holds the values of each of its versions: a value
    /// only an older version has is held, by the node.
    #[test]
    fn a_version_of_a_temporal_node_holds_its_value() {
        use coordinode_core::graph::node::encode_temporal_node_key;
        let (engine, _d) = engine();
        for (valid_from, value) in [(100, "old@x"), (200, "new@x")] {
            engine
                .put(
                    Partition::NodeHistory,
                    &encode_temporal_node_key(SHARD, node(4), valid_from),
                    &record(&engine, "User", email(value)),
                )
                .expect("put version");
        }

        for value in ["old@x", "new@x"] {
            assert_eq!(
                decide(&engine, &claim(9, email(value), None, 1_000), &[]),
                Verdict::HeldBy {
                    holder: node(4),
                    values: vec![email(value)],
                },
                "{value}"
            );
        }
        assert_eq!(
            decide(&engine, &claim(4, email("old@x"), None, 1_000), &[]),
            Verdict::Holds,
            "the node's own versions"
        );
    }

    /// A stored row that is not a node record refuses the decision rather
    /// than being passed over: a value it may hold cannot be proved free.
    #[test]
    fn an_undecodable_row_decides_nothing() {
        let (engine, _d) = engine();
        engine
            .put(
                Partition::Node,
                &encode_node_key(SHARD, node(1)),
                &[0xC1, 0xFF],
            )
            .expect("put bytes");

        assert!(
            evaluate(
                &engine,
                &claim(2, email("a@x"), None, 1_000),
                &[],
                &BTreeMap::new(),
                engine.snapshot()
            )
            .is_err()
        );
    }

    /// A decision that would read more stored rows than the limit is left
    /// unresolved, never called a duplicate or a pass.
    #[test]
    fn a_decision_past_the_limit_is_over_limit() {
        let (engine, _d) = engine();
        for id in 1..=3 {
            store(&engine, id, "User", email(&format!("{id}@x")));
        }

        assert_eq!(
            decide(&engine, &claim(9, email("free@x"), None, 2), &[]),
            Verdict::OverLimit { limit: 2 }
        );
        assert_eq!(
            decide(&engine, &claim(9, email("free@x"), None, 3), &[]),
            Verdict::Holds
        );
        // Rows the build covered are not read, so the same limit suffices.
        assert_eq!(
            decide(&engine, &claim(9, email("free@x"), Some(2), 1), &[]),
            Verdict::Holds
        );
    }
}
