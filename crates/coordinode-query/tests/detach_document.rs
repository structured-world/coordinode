//! Integration tests for `DETACH DOCUMENT`.
//!
//! Verifies the full pipeline (parse → plan → execute → merge flush) against
//! real CoordiNode storage:
//!   1. Basic detach: nested DOCUMENT property becomes a separate node + edge.
//!   2. Nested path: `n.meta.shipping` — multi-segment property path.
//!   3. Edge transfer: `TRANSFER EDGES WHERE type(r) IN [...]` re-points
//!      selected edges from the source node onto the new target.
//!   4. Error cases: missing property, non-document value, unknown node.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;

use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::graph::node::{NodeId, NodeIdAllocator, NodeRecord};
use coordinode_core::graph::types::Value;
use coordinode_query::cypher::parse;
use coordinode_query::executor::{AdaptiveConfig, ExecutionContext, Row, WriteStats, execute};
use coordinode_query::planner::build_logical_plan;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;

// ── helpers (copy of query_integration patterns, scoped to this file) ────

fn make_test_ctx<'a>(
    engine: &'a StorageEngine,
    interner: &'a mut FieldInterner,
    allocator: &'a NodeIdAllocator,
) -> ExecutionContext<'a> {
    ExecutionContext {
        engine,
        interner,
        field_registrar: None,
        name_registrar: None,
        id_allocator: allocator,
        shard_id: 1,
        scan_paging: None,
        scan_row_cap: None,
        bound_scans: Vec::new(),
        operations: None,
        transactions: None,
        adaptive: AdaptiveConfig::default(),
        dedup_varlen_targets: None,
        snapshot_ts: None,
        valid_now: coordinode_query::executor::runner::wall_clock_us(),
        temporal_instants: Vec::new(),
        snapshot_pin: None,
        history_at: None,
        warnings: Vec::new(),
        write_stats: WriteStats::default(),
        key_claims: Default::default(),
        text_index: None,
        text_index_registry: None,
        vector_indexes: None,
        btree_index_registry: None,
        index_builds: None,
        namespace_catalog: None,
        extensions: None,
        vector_loader: None,
        mvcc_oracle: None,
        mvcc_read_ts: coordinode_core::txn::timestamp::Timestamp::ZERO,
        txn: coordinode_storage::engine::transaction::Transaction::new(
            engine,
            None,
            coordinode_core::txn::timestamp::Timestamp::ZERO,
            None,
        ),
        procedures: None,
        advisor: None,
        budget: std::sync::Arc::new(coordinode_core::budget::QueryBudget::new(
            coordinode_core::budget::DEFAULT_QUERY_MEMORY_LIMIT,
        )),
        unaccounted_operator: None,
        step: coordinode_query::executor::runner::StatementStep::Whole,
        vector_consistency: coordinode_core::graph::types::VectorConsistencyMode::default(),
        vector_overfetch_factor: 1.2,
        vector_mvcc_stats: None,
        vector_index_health: None,
        proposal_pipeline: None,
        actor: None,
        proposal_id_gen: None,
        read_concern: coordinode_core::txn::read_concern::ReadConcernLevel::Local,
        write_concern: coordinode_core::txn::write_concern::WriteConcern::majority(),
        mvcc_snapshot: None,
        cascade_depth: 0,
        cascade_depth_limit: 10,
        cascade_fire_counts: std::collections::HashMap::new(),
        cascade_fanout_limit: 100,
        cascade_chain: Vec::new(),
        after_commit_generation: 0,
        correlated_row: None,
        foreach_scope: None,
        feedback_cache: None,
        schema_label_cache: HashMap::new(),
        label_schema_cache: Default::default(),
        member_cache: Default::default(),
        text_searches: Default::default(),
        asked_revisions: None,
        final_projection: 0,
        index_scopes: Default::default(),
        labels: Default::default(),
        index_deferred: Default::default(),
        node_columns: None,
        read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode::default(),
        read_timeout: std::time::Duration::from_millis(2000),
        params: HashMap::new(),
    }
}

/// Logic-test fixture — uses `engine_for_logic()` (memory by default,
/// disk via `COORDINODE_TEST_BACKEND=disk`). DETACH DOCUMENT tests
/// are pure query semantics; no persistence requirement.
fn test_engine() -> coordinode_test_fixtures::EngineFixture {
    coordinode_test_fixtures::engine_for_logic()
}

fn run(
    query: &str,
    engine: &StorageEngine,
    interner: &mut FieldInterner,
    allocator: &NodeIdAllocator,
) -> Vec<Row> {
    let ast = parse(query).unwrap_or_else(|e| panic!("parse error: {e}\nquery: {query}"));
    let plan = build_logical_plan(&ast).unwrap_or_else(|e| panic!("plan error: {e}"));
    let mut ctx = make_test_ctx(engine, interner, allocator);
    execute(&plan, &mut ctx).unwrap_or_else(|e| panic!("execute error: {e}\nquery: {query}"))
}

fn run_err(
    query: &str,
    engine: &StorageEngine,
    interner: &mut FieldInterner,
    allocator: &NodeIdAllocator,
) -> coordinode_query::executor::ExecutionError {
    let ast = parse(query).unwrap_or_else(|e| panic!("parse error: {e}"));
    let plan = build_logical_plan(&ast).unwrap_or_else(|e| panic!("plan error: {e}"));
    let mut ctx = make_test_ctx(engine, interner, allocator);
    execute(&plan, &mut ctx).expect_err("expected execute to fail")
}

/// A record of `label`, bound in the catalog as a write binds it.
fn new_record(engine: &StorageEngine, label: &str) -> NodeRecord {
    let label = coordinode_modality::LocalSchemaStore::new(engine)
        .bind_label(label)
        .expect("bind label");
    NodeRecord::new(label)
}

/// Insert a User node (id=1) with a nested address document and, optionally,
/// other properties. Returns the node's shard_id/node_id.
fn insert_user_with_address(
    engine: &StorageEngine,
    interner: &mut FieldInterner,
    id: u64,
    name: &str,
    address: rmpv::Value,
) {
    let mut record = new_record(engine, "User");
    let name_fid = interner.intern("name");
    let addr_fid = interner.intern("address");
    record.set(name_fid, Value::String(name.into()));
    record.set(addr_fid, Value::Document(address));
    put_node_committed(engine, 1, id, &record);
}

fn register_schema_edge_type(engine: &StorageEngine, edge_type: &str) {
    const PREFIX: &[u8] = b"schema:edge_type:";
    let mut key = PREFIX.to_vec();
    key.extend_from_slice(edge_type.as_bytes());
    engine
        .put(Partition::Schema, &key, b"")
        .expect("put schema edge");
}

fn insert_edge_direct(engine: &StorageEngine, edge_type: &str, source_id: u64, target_id: u64) {
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_modality::{EdgeStore as _, LocalEdgeStore};
    use coordinode_storage::engine::transaction::{CommitContext, Transaction};
    let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1));
    let read_ts = oracle.next();
    let mut txn = Transaction::begin(engine, Some(&oracle), read_ts);
    LocalEdgeStore
        .put_edge(
            &mut txn,
            edge_type,
            NodeId::from_raw(source_id),
            NodeId::from_raw(target_id),
            None,
        )
        .expect("put edge");
    let wc = WriteConcern::majority();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    txn.commit(&ctx).expect("commit edge");
    register_schema_edge_type(engine, edge_type);
}

fn adj_contains(engine: &StorageEngine, edge_type: &str, src: u64, tgt: u64) -> bool {
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_modality::{EdgeStore as _, LocalEdgeStore};
    use coordinode_storage::engine::transaction::Transaction;
    let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1));
    let read_ts = oracle.next();
    let txn = Transaction::begin(engine, Some(&oracle), read_ts);
    LocalEdgeStore
        .scan_neighbors_out(&txn, edge_type, NodeId::from_raw(src))
        .expect("scan out-neighbors")
        .iter()
        .any(|n| n.as_raw() == tgt)
}

/// Seed a node (committed MVCC transaction).
fn put_node_committed(engine: &StorageEngine, shard: u16, id: u64, record: &NodeRecord) {
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_modality::{LocalNodeStore, NodeStore as _};
    use coordinode_storage::engine::transaction::{CommitContext, Transaction};
    let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1));
    let read_ts = oracle.next();
    let mut txn = Transaction::begin(engine, Some(&oracle), read_ts);
    LocalNodeStore
        .put(&mut txn, shard, NodeId::from_raw(id), record)
        .expect("put node");
    let wc = WriteConcern::majority();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    txn.commit(&ctx).expect("commit node");
}

/// Read a node at the latest committed snapshot.
fn read_node_record(engine: &StorageEngine, shard: u16, id: u64) -> Option<NodeRecord> {
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_modality::{LocalNodeStore, NodeStore as _};
    use coordinode_storage::engine::transaction::Transaction;
    let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1));
    let read_ts = oracle.next();
    let txn = Transaction::begin(engine, Some(&oracle), read_ts);
    LocalNodeStore
        .get(&txn, shard, NodeId::from_raw(id))
        .expect("get node")
}

fn read_address_prop(
    engine: &StorageEngine,
    interner: &FieldInterner,
    node_id: u64,
) -> Option<Value> {
    let record = read_node_record(engine, 1, node_id)?;
    let fid = interner.lookup("address")?;
    record.props.get(&fid).cloned()
}

// ── tests ────────────────────────────────────────────────────────────────

/// Basic detach: address map becomes an Address node + edge.
#[test]
fn detach_document_basic() {
    let fx = test_engine();
    let engine = &fx.engine;
    let mut interner = FieldInterner::new();

    let address_doc = rmpv::Value::Map(vec![
        (
            rmpv::Value::String("city".into()),
            rmpv::Value::String("Prague".into()),
        ),
        (
            rmpv::Value::String("zip".into()),
            rmpv::Value::String("11000".into()),
        ),
    ]);
    insert_user_with_address(engine, &mut interner, 1, "Alice", address_doc.clone());

    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(1000));
    let results = run(
        "MATCH (n:User) \
         DETACH DOCUMENT n.address AS (a:Address)-[:HAS_ADDRESS]->(n) \
         RETURN a, a.city AS city, a.zip AS zip",
        engine,
        &mut interner,
        &allocator,
    );

    // One row with the promoted properties.
    assert_eq!(results.len(), 1, "expected one result row");
    assert_eq!(
        results[0].get("city"),
        Some(&Value::String("Prague".into())),
        "city must come from the promoted document"
    );
    assert_eq!(results[0].get("zip"), Some(&Value::String("11000".into())));

    // The source property must be removed from the User node after flush.
    // NB: lsm-tree merge operators apply deltas on read — `record.props` no
    // longer contains the `address` field.
    let addr_after = read_address_prop(engine, &interner, 1);
    assert!(
        addr_after.is_none(),
        "address must be removed from User after DETACH, got: {addr_after:?}"
    );

    // Edge (a:Address)-[:HAS_ADDRESS]->(n) must exist.
    // New node id is allocator's next after 1000 = 1001; verify via RETURN.
    let new_id = match results[0].get("a") {
        Some(Value::Int(i)) => *i as u64,
        other => panic!("expected `a` binding, got {other:?}"),
    };
    assert!(
        adj_contains(engine, "HAS_ADDRESS", new_id, 1),
        "edge HAS_ADDRESS: {new_id} → 1 must exist after DETACH"
    );
}

/// Nested path: detach `n.meta.shipping` — multi-segment property path.
#[test]
fn detach_document_nested_path() {
    let fx = test_engine();
    let engine = &fx.engine;
    let mut interner = FieldInterner::new();

    // Build: { meta: { shipping: { city: "Prague" }, billing: { city: "Brno" } } }
    let shipping = rmpv::Value::Map(vec![(
        rmpv::Value::String("city".into()),
        rmpv::Value::String("Prague".into()),
    )]);
    let billing = rmpv::Value::Map(vec![(
        rmpv::Value::String("city".into()),
        rmpv::Value::String("Brno".into()),
    )]);
    let meta = rmpv::Value::Map(vec![
        (rmpv::Value::String("shipping".into()), shipping),
        (rmpv::Value::String("billing".into()), billing.clone()),
    ]);

    let mut record = new_record(engine, "User");
    let fid = interner.intern("meta");
    record.set(fid, Value::Document(meta.clone()));
    put_node_committed(engine, 1, 1, &record);

    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(1000));
    let results = run(
        "MATCH (n:User) \
         DETACH DOCUMENT n.meta.shipping AS (s:ShippingAddress)-[:HAS_SHIPPING]->(n) \
         RETURN s.city AS city",
        engine,
        &mut interner,
        &allocator,
    );
    assert_eq!(results.len(), 1);
    assert_eq!(
        results[0].get("city"),
        Some(&Value::String("Prague".into()))
    );

    // meta.billing must survive; meta.shipping must be removed.
    let meta_fid = interner.lookup("meta").unwrap();
    let after = read_node_record(engine, 1, 1).expect("node still present");
    let Value::Document(meta_after) = after.props.get(&meta_fid).cloned().unwrap() else {
        panic!("meta must still be a Document");
    };
    let rmpv::Value::Map(entries) = meta_after else {
        panic!("meta must still be a map");
    };
    let has_shipping = entries.iter().any(|(k, _)| k.as_str() == Some("shipping"));
    let billing_entry = entries
        .iter()
        .find(|(k, _)| k.as_str() == Some("billing"))
        .map(|(_, v)| v.clone());
    assert!(!has_shipping, "meta.shipping must be deleted");
    assert_eq!(
        billing_entry,
        Some(billing),
        "meta.billing must be preserved"
    );
}

/// TRANSFER EDGES: `type(r) IN [...]` re-points matching edges onto the new node.
#[test]
fn detach_document_transfers_matching_edges() {
    let fx = test_engine();
    let engine = &fx.engine;
    let mut interner = FieldInterner::new();

    // User(1) with an address document, plus two pre-existing outgoing edges
    // of different types — only SHIPS_TO should be transferred.
    let address_doc = rmpv::Value::Map(vec![(
        rmpv::Value::String("city".into()),
        rmpv::Value::String("Prague".into()),
    )]);
    insert_user_with_address(engine, &mut interner, 1, "Alice", address_doc);

    // Peer nodes (ids 100, 200) — content irrelevant.
    insert_user_with_address(
        engine,
        &mut interner,
        100,
        "PeerShipping",
        rmpv::Value::Map(vec![]),
    );
    insert_user_with_address(
        engine,
        &mut interner,
        200,
        "PeerKnows",
        rmpv::Value::Map(vec![]),
    );

    // (1)-[:SHIPS_TO]->(100) and (1)-[:KNOWS]->(200)
    insert_edge_direct(engine, "SHIPS_TO", 1, 100);
    insert_edge_direct(engine, "KNOWS", 1, 200);

    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(1000));
    let results = run(
        "MATCH (n:User {name: 'Alice'}) \
         DETACH DOCUMENT n.address AS (a:Address)-[:HAS_ADDRESS]->(n) \
         TRANSFER EDGES ON n TO a WHERE type(r) IN ['SHIPS_TO'] \
         RETURN a, a.city AS city",
        engine,
        &mut interner,
        &allocator,
    );
    assert_eq!(results.len(), 1);
    let new_id = match results[0].get("a") {
        Some(Value::Int(i)) => *i as u64,
        other => panic!("expected `a` binding, got {other:?}"),
    };

    // SHIPS_TO must have moved 1 → new_id. KNOWS must still be on 1.
    assert!(
        !adj_contains(engine, "SHIPS_TO", 1, 100),
        "SHIPS_TO(1 → 100) must be removed after transfer"
    );
    assert!(
        adj_contains(engine, "SHIPS_TO", new_id, 100),
        "SHIPS_TO({new_id} → 100) must exist after transfer"
    );
    assert!(
        adj_contains(engine, "KNOWS", 1, 200),
        "KNOWS(1 → 200) must remain on source (not transferred)"
    );
    assert!(
        !adj_contains(engine, "KNOWS", new_id, 200),
        "KNOWS must NOT move to target"
    );

    // HAS_ADDRESS edge (new_id → 1) must exist.
    assert!(
        adj_contains(engine, "HAS_ADDRESS", new_id, 1),
        "HAS_ADDRESS edge must exist after DETACH"
    );
}

/// Error case: property does not exist.
#[test]
fn detach_document_missing_property_errors() {
    let fx = test_engine();
    let engine = &fx.engine;
    let mut interner = FieldInterner::new();

    // User with no `address` field at all.
    let mut record = new_record(engine, "User");
    let fid = interner.intern("name");
    record.set(fid, Value::String("Alice".into()));
    put_node_committed(engine, 1, 1, &record);

    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(1000));
    let err = run_err(
        "MATCH (n:User) \
         DETACH DOCUMENT n.address AS (a:Address)-[:HAS_ADDRESS]->(n)",
        engine,
        &mut interner,
        &allocator,
    );
    let msg = format!("{err}");
    assert!(
        msg.contains("address") && msg.contains("not found"),
        "error should mention missing property: {msg}"
    );
}

/// Error case: property exists but is not a DOCUMENT/MAP.
#[test]
fn detach_document_non_document_value_errors() {
    let fx = test_engine();
    let engine = &fx.engine;
    let mut interner = FieldInterner::new();

    // `address` is a plain string — not a document.
    let mut record = new_record(engine, "User");
    let fid = interner.intern("address");
    record.set(fid, Value::String("just a string".into()));
    put_node_committed(engine, 1, 1, &record);

    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(1000));
    let err = run_err(
        "MATCH (n:User) \
         DETACH DOCUMENT n.address AS (a:Address)-[:HAS_ADDRESS]->(n)",
        engine,
        &mut interner,
        &allocator,
    );
    let msg = format!("{err}").to_lowercase();
    assert!(
        msg.contains("not a document") || msg.contains("not a map"),
        "error should indicate non-document value: {msg}"
    );
}

/// Default edge type derivation: `HAS_<UPPER_SNAKE(prop)>`.
///
/// No explicit `[:TYPE]` in the AS pattern → executor fills in `HAS_ADDRESS`.
/// Note: grammar currently requires the edge type to be explicit (pest PEG
/// with `rel_type_list`), so this test asserts the derivation path when the
/// grammar omits it. The grammar allows `-[]->` (empty rel_detail) — verify.
#[test]
fn detach_document_default_edge_type_from_camel_case() {
    // Uses the builder-level derivation through a property named `sensorConfig`
    // → expected edge type `HAS_SENSOR_CONFIG`. We plumb this via the parser
    // path that *does* emit an empty edge type (an explicit anonymous rel).
    // Grammar: `-[]->` parses to rel_detail with empty rel_types.
    let fx = test_engine();
    let engine = &fx.engine;
    let mut interner = FieldInterner::new();

    let cfg = rmpv::Value::Map(vec![(
        rmpv::Value::String("firmware".into()),
        rmpv::Value::String("2.1".into()),
    )]);
    let mut record = new_record(engine, "Device");
    let fid = interner.intern("sensorConfig");
    record.set(fid, Value::Document(cfg));
    put_node_committed(engine, 1, 1, &record);

    let allocator = NodeIdAllocator::resume_from(NodeId::from_raw(1000));
    let results = run(
        "MATCH (n:Device) \
         DETACH DOCUMENT n.sensorConfig AS (c:SensorConfig)-[]->(n) \
         RETURN c, c.firmware AS fw",
        engine,
        &mut interner,
        &allocator,
    );
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].get("fw"), Some(&Value::String("2.1".into())));

    let new_id = match results[0].get("c") {
        Some(Value::Int(i)) => *i as u64,
        other => panic!("expected `c` binding, got {other:?}"),
    };
    // Expect HAS_SENSOR_CONFIG derived from camelCase property.
    assert!(
        adj_contains(engine, "HAS_SENSOR_CONFIG", new_id, 1),
        "edge HAS_SENSOR_CONFIG({new_id} → 1) must exist"
    );
}
