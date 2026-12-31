//! Standalone restart regression tests.
//!
//! Each test covers the gRPC/standalone path, which the embedded API cannot
//! reproduce because it bypasses proto serialisation for schema creation:
//! vector writes against a gRPC-declared VECTOR property, MERGE on a unique
//! key, vector search on a FLEXIBLE label, MATCH visibility in FLEXIBLE mode,
//! and startup after an unclean shutdown, each before and after a restart.
//!
//! ## Running
//!
//! ```bash
//! cargo build -p coordinode-server
//! cargo nextest run -p coordinode-integration
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_client::{CoordinodeClient, Value};
use coordinode_integration::harness::CoordinodeProcess;
use coordinode_integration::proto::common::{
    PropertyValue, Vector, property_value::Value as PvKind,
};
use coordinode_integration::proto::query::{ExecuteCypherRequest, Row};
use coordinode_integration::proto::v2::graph::{
    ConstraintKind, CreateConstraintRequest, CreateLabelRequest, PropertyDefinition, PropertyType,
    ScalarType, SchemaMode, VectorType, create_constraint_request, property_type,
};
use std::collections::HashMap;

// ── Helpers ───────────────────────────────────────────────────────────────────

/// A stored property of type `t`.
fn property(name: &str, t: property_type::Type, required: bool) -> PropertyDefinition {
    PropertyDefinition {
        name: name.to_string(),
        r#type: Some(PropertyType { r#type: Some(t) }),
        required,
        default_value: None,
    }
}

fn string_type() -> property_type::Type {
    property_type::Type::Scalar(ScalarType::String as i32)
}

/// A vector type with no fixed length: values of any length are accepted.
fn any_vector_type() -> property_type::Type {
    property_type::Type::Vector(VectorType {
        dimensions: 0,
        metric: 0,
    })
}

/// Define label `name` with `properties` in `mode`.
async fn create_label(
    proc: &CoordinodeProcess,
    name: &str,
    properties: Vec<PropertyDefinition>,
    mode: SchemaMode,
) {
    proc.schema_client()
        .await
        .create_label(CreateLabelRequest {
            name: name.to_string(),
            properties,
            computed_properties: vec![],
            schema_mode: mode as i32,
            temporal: false,
            kind: 0,
            implies: vec![],
        })
        .await
        .expect("create_label");
}

/// Require `property` of `label` to be unique, through a named constraint.
async fn require_unique(proc: &CoordinodeProcess, label: &str, property: &str) {
    proc.schema_client()
        .await
        .create_constraint(CreateConstraintRequest {
            name: String::new(),
            target: Some(create_constraint_request::Target::Label(label.to_string())),
            properties: vec![property.to_string()],
            kind: ConstraintKind::Unique as i32,
            property_type: None,
            if_not_exists: false,
            wait: None,
            on_duplicate_rename: String::new(),
            scope: None,
        })
        .await
        .expect("create_constraint");
}

/// Execute a Cypher query on a connection of its own, as a reader that knows
/// nothing of earlier statements, and return rows as column-name →
/// PropertyValue maps. Statements that depend on one another go through
/// [`CoordinodeProcess::application`].
async fn cypher(
    proc: &CoordinodeProcess,
    query: &str,
    params: HashMap<String, PropertyValue>,
) -> Result<Vec<HashMap<String, PropertyValue>>, tonic::Status> {
    let mut client = proc.cypher_client().await;
    let resp = client
        .execute_cypher(ExecuteCypherRequest {
            query: query.to_string(),
            parameters: params,
            // PRIMARY / LOCAL defaults — sufficient for regression tests.
            read_preference: 0,
            read_concern: None,
            write_concern: None,
            ..Default::default()
        })
        .await?
        .into_inner();

    let columns = resp.columns;
    let rows = resp
        .rows
        .into_iter()
        .map(|Row { values }| {
            columns
                .iter()
                .zip(values)
                .map(|(col, v)| (col.clone(), v))
                .collect::<HashMap<_, _>>()
        })
        .collect();
    Ok(rows)
}

/// Execute a Cypher query with no parameters.
async fn cypher_q(
    proc: &CoordinodeProcess,
    query: &str,
) -> Result<Vec<HashMap<String, PropertyValue>>, tonic::Status> {
    cypher(proc, query, HashMap::new()).await
}

/// Build a `PropertyValue` wrapping a `Vec<f32>` (VECTOR).
fn pv_vector(values: Vec<f32>) -> PropertyValue {
    PropertyValue {
        value: Some(PvKind::VectorValue(Vector { values })),
    }
}

/// Build a `PropertyValue` wrapping a string.
fn pv_string(s: &str) -> PropertyValue {
    PropertyValue {
        value: Some(PvKind::StringValue(s.to_string())),
    }
}

// ── Vector property declared over gRPC ────────────────────────────────────────

/// A VECTOR property declared over gRPC without dimensions records 0
/// ("unset"), and a vector of any length must be accepted.
#[tokio::test]
async fn vector_write_to_grpc_declared_property_succeeds() {
    let proc = CoordinodeProcess::start().await;

    create_label(
        &proc,
        "VecNode",
        vec![property("emb", any_vector_type(), false)],
        SchemaMode::Strict,
    )
    .await;

    // Write a 4-dimensional vector — must succeed even though schema has dimensions=0.
    let mut params = HashMap::new();
    params.insert("vec".to_string(), pv_vector(vec![0.1, 0.2, 0.3, 0.4]));
    let result = cypher(&proc, "CREATE (n:VecNode {emb: $vec}) RETURN n", params).await;
    assert!(
        result.is_ok(),
        "vector write must succeed when schema has dimensions=0. Got: {:?}",
        result.err()
    );
    assert_eq!(result.unwrap().len(), 1, "should return 1 created node");
    proc.stop().await;
}

/// The dimensions=0 schema persists on disk; after a restart it is reloaded
/// as-is and a vector write must still be accepted.
#[tokio::test]
async fn vector_zero_dimensions_survives_restart() {
    let proc = CoordinodeProcess::start().await;

    // Step 1: create schema + write initial vector BEFORE restart.
    create_label(
        &proc,
        "VecRestart",
        vec![property("emb", any_vector_type(), false)],
        SchemaMode::Strict,
    )
    .await;

    let mut params = HashMap::new();
    params.insert("vec".to_string(), pv_vector(vec![1.0, 0.0, 0.0]));
    cypher(&proc, "CREATE (n:VecRestart {emb: $vec})", params)
        .await
        .expect("first write before restart");

    // Step 2: restart the process (same data dir).
    let proc = proc.restart().await;

    // Step 3: write another vector after restart — must NOT fail with dimension mismatch.
    let mut client = proc.application().await;
    let params = HashMap::from([("vec".to_string(), Value::Vector(vec![0.0, 1.0, 0.0]))]);
    let result = client
        .execute_cypher_with_params("CREATE (n:VecRestart {emb: $vec})", params)
        .await;
    assert!(
        result.is_ok(),
        "vector write after restart must succeed. Got: {:?}",
        result.err()
    );

    // Step 4: the client that wrote the second reads both.
    let rows = client
        .execute_cypher("MATCH (n:VecRestart) RETURN n")
        .await
        .expect("match after restart");
    assert_eq!(rows.len(), 2, "both nodes must survive restart");
    drop(client);
    proc.stop().await;
}

/// A vector written before a crash is there after it: the write was
/// acknowledged, so every property of it is in the log and comes back with
/// the node, not only the node itself.
#[tokio::test]
async fn a_vector_property_survives_a_crash() {
    let proc = CoordinodeProcess::start().await;
    create_label(
        &proc,
        "VecCrash",
        vec![property("emb", any_vector_type(), false)],
        SchemaMode::Strict,
    )
    .await;
    let mut params = HashMap::new();
    params.insert("vec".to_string(), pv_vector(vec![1.0, 0.0, 0.0]));
    cypher(&proc, "CREATE (n:VecCrash {emb: $vec})", params)
        .await
        .expect("write before the kill");

    let proc = proc.restart_unclean().await;

    let rows = cypher_q(&proc, "MATCH (n:VecCrash) RETURN n.emb AS emb")
        .await
        .expect("read after the restart");
    assert_eq!(rows.len(), 1, "the node survives");
    match &rows[0]["emb"].value {
        Some(PvKind::VectorValue(v)) => assert_eq!(v.values, [1.0, 0.0, 0.0]),
        other => panic!("the vector did not survive the crash: {other:?}"),
    }
    proc.stop().await;
}

/// Property names a statement learns only while it runs, from the keys of a
/// map parameter, read back after a crash like any other: each name is
/// registered before the write that uses it, not repaired after it.
#[tokio::test]
async fn properties_named_by_a_map_survive_a_crash() {
    let proc = CoordinodeProcess::start().await;
    let mut client = proc.application().await;
    client
        .execute_cypher("CREATE (n:DynCrash {k: 1})")
        .await
        .expect("create before the kill");
    let entries = HashMap::from([
        ("colour".to_string(), Value::String("red".to_string())),
        ("size".to_string(), Value::String("large".to_string())),
    ]);
    let set = client
        .execute_cypher_with_params(
            "MATCH (n:DynCrash) SET n += $m RETURN n.k AS k",
            HashMap::from([("m".to_string(), Value::Map(entries))]),
        )
        .await
        .expect("set from a map before the kill");
    assert_eq!(set.len(), 1, "the node is found and set");
    drop(client);

    let proc = proc.restart_unclean().await;

    let rows = cypher_q(
        &proc,
        "MATCH (n:DynCrash) RETURN n.colour AS colour, n.size AS size",
    )
    .await
    .expect("read after the restart");
    assert_eq!(rows.len(), 1, "the node survives");
    assert_eq!(
        rows[0]["colour"],
        pv_string("red"),
        "colour after the crash"
    );
    assert_eq!(rows[0]["size"], pv_string("large"), "size after the crash");
    proc.stop().await;
}

// ── MERGE on a unique key ─────────────────────────────────────────────────────

/// MERGE on an existing unique node must take the ON MATCH branch, not raise
/// a unique constraint violation.
#[tokio::test]
async fn merge_on_existing_unique_key_matches() {
    let proc = CoordinodeProcess::start().await;

    create_label(
        &proc,
        "UniqueNode",
        vec![property("id", string_type(), true)],
        SchemaMode::Strict,
    )
    .await;
    require_unique(&proc, "UniqueNode", "id").await;

    // Create the initial node.
    let mut client = proc.application().await;
    let params = HashMap::from([("val".to_string(), Value::String("node-x1".to_string()))]);
    client
        .execute_cypher_with_params("CREATE (n:UniqueNode {id: $val})", params.clone())
        .await
        .expect("create node");

    // MERGE on the same key must not raise a unique constraint violation.
    let result = client
        .execute_cypher_with_params(
            "MERGE (n:UniqueNode {id: $val}) ON MATCH SET n.id = $val RETURN n.id",
            params,
        )
        .await;
    drop(client);
    assert!(
        result.is_ok(),
        "MERGE on existing unique node must succeed (ON MATCH). Got: {:?}",
        result.err()
    );
    assert_eq!(result.unwrap().len(), 1, "should return 1 matched node");
    proc.stop().await;
}

/// An index copy a server used is closed by a graceful stop: the next start
/// uses it at once and records no check of it. A crash leaves the copy as it
/// was in use, so the next start checks it before it serves again.
#[tokio::test]
async fn index_copies_in_use_are_checked_after_a_crash_only() {
    let proc = CoordinodeProcess::start().await;
    let lookup = "MATCH (n:G {code: 'a'}) RETURN n.code AS code";
    let mut client = proc.application().await;
    client
        .execute_cypher("CREATE INDEX g_code ON :G(code)")
        .await
        .expect("index");
    client
        .execute_cypher("CREATE (:G {code: 'a'})")
        .await
        .expect("node");
    let found = client.execute_cypher(lookup).await.expect("lookup");
    assert_eq!(found.len(), 1);
    drop(client);

    let proc = proc.restart().await;
    assert!(
        cypher_q(&proc, "CALL db.indexChecks()")
            .await
            .expect("checks")
            .is_empty(),
        "a graceful stop leaves no copy to check"
    );
    assert_eq!(cypher_q(&proc, lookup).await.expect("lookup").len(), 1);

    let proc = proc.restart_unclean().await;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let checks = cypher_q(&proc, "CALL db.indexChecks()")
            .await
            .expect("checks");
        if !checks.is_empty() {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the copy in use at the crash was never checked"
        );
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    assert_eq!(
        cypher_q(&proc, lookup).await.expect("lookup").len(),
        1,
        "answered while and after the copy is checked"
    );
    proc.stop().await;
}

/// Same as above across a restart, through the schema reload path.
#[tokio::test]
async fn merge_on_existing_unique_key_matches_after_restart() {
    let proc = CoordinodeProcess::start().await;

    create_label(
        &proc,
        "UniqueRestart",
        vec![property("id", string_type(), true)],
        SchemaMode::Strict,
    )
    .await;
    require_unique(&proc, "UniqueRestart", "id").await;

    // Create node before restart.
    let mut params = HashMap::new();
    params.insert("val".to_string(), pv_string("restart-key-1"));
    cypher(&proc, "CREATE (n:UniqueRestart {id: $val})", params)
        .await
        .expect("create before restart");

    // Restart.
    let proc = proc.restart().await;

    // MERGE after restart must not throw unique constraint.
    let mut params = HashMap::new();
    params.insert("val".to_string(), pv_string("restart-key-1"));
    let result = cypher(
        &proc,
        "MERGE (n:UniqueRestart {id: $val}) ON MATCH SET n.id = $val RETURN n.id",
        params,
    )
    .await;
    assert!(
        result.is_ok(),
        "MERGE on existing unique node after restart must succeed. Got: {:?}",
        result.err()
    );
    assert_eq!(result.unwrap().len(), 1, "should return 1 matched node");
    proc.stop().await;
}

// ── Vector search on a FLEXIBLE label across a restart ────────────────────────

/// Vector similarity search on a FLEXIBLE label must return the same number
/// of results after a graceful restart as before it: the nodes survive and
/// their vectors are readable and searchable again.
#[tokio::test]
async fn flexible_vector_search_survives_restart() {
    let proc = CoordinodeProcess::start().await;

    // Create a Flexible-mode label with a VECTOR property.
    create_label(
        &proc,
        "FlexVec",
        vec![property("emb", any_vector_type(), false)],
        SchemaMode::Flexible,
    )
    .await;

    // Insert nodes with vectors before restart.
    let mut client = proc.application().await;
    for i in 0u32..5 {
        let v = i as f32 / 4.0;
        let vec = Value::Vector(vec![v, 1.0 - v, 0.5, 0.5]);
        client
            .execute_cypher_with_params(
                "CREATE (n:FlexVec {emb: $vec})",
                HashMap::from([("vec".to_string(), vec)]),
            )
            .await
            .expect("create flex node");
    }

    // Verify vector search works before restart, over every node written.
    let qvec = Value::Vector(vec![0.0, 1.0, 0.5, 0.5]);
    let rows_before = client
        .execute_cypher_with_params(
            "MATCH (n:FlexVec) RETURN vector_similarity(n.emb, $qvec) AS score ORDER BY score DESC LIMIT 3",
            HashMap::from([("qvec".to_string(), qvec)]),
        )
        .await
        .expect("vector search before restart");
    assert_eq!(rows_before.len(), 3, "the three nearest before restart");
    drop(client);

    // Restart.
    let proc = proc.restart().await;

    // Diagnostic: verify nodes still exist after restart.
    let count_rows = cypher_q(&proc, "MATCH (n:FlexVec) RETURN count(n) AS cnt")
        .await
        .expect("count after restart");
    let node_count = count_rows
        .first()
        .and_then(|r| r.get("cnt"))
        .cloned()
        .unwrap_or_default();
    assert_eq!(
        node_count,
        coordinode_integration::proto::common::PropertyValue {
            value: Some(coordinode_integration::proto::common::property_value::Value::IntValue(5))
        },
        "5 nodes must still exist after restart, got {node_count:?}"
    );

    // Diagnostic: verify n.emb is readable after restart.
    let emb_rows = cypher_q(&proc, "MATCH (n:FlexVec) RETURN n.emb LIMIT 1")
        .await
        .expect("emb read after restart");
    assert!(
        !emb_rows.is_empty(),
        "MATCH FlexVec must return at least 1 row after restart"
    );

    // Vector search must still return results after restart.
    let mut params = HashMap::new();
    params.insert("qvec".to_string(), pv_vector(vec![0.0, 1.0, 0.5, 0.5]));
    let rows_after = cypher(
        &proc,
        "MATCH (n:FlexVec) RETURN vector_similarity(n.emb, $qvec) AS score ORDER BY score DESC LIMIT 3",
        params,
    )
    .await
    .expect("vector search after restart");
    assert!(
        !rows_after.is_empty(),
        "vector search must return results after restart (HNSW must be rebuilt). Got 0 rows.\
         \nNote: 5 nodes exist (checked above), n.emb readable (checked above).\
         \nFailing in VectorTopK or vector_similarity evaluation."
    );
    assert_eq!(
        rows_after.len(),
        rows_before.len(),
        "result count must be same before and after restart"
    );
    proc.stop().await;
}

// ── SIGKILL restart: crash recovery (no graceful shutdown) ───────────────────

/// A server killed with SIGKILL must start again and accept queries.
///
/// After an unclean shutdown the Raft oplog segment can be on disk while the
/// LSM key `raft:oplog:last_log_id` is not, so `LogStore::open()` has to
/// recover the last log id from the segment files; treating the log as empty
/// would re-initialise it and fail creating a segment that already exists.
///
/// The node count is not asserted: whether the last writes reached the log
/// before the kill is not under the test's control.
#[tokio::test]
async fn sigkill_restart_survives_without_crash() {
    let proc = CoordinodeProcess::start().await;

    // Write several nodes to ensure the Raft log has entries fsynced.
    for i in 0u32..5 {
        let mut params = HashMap::new();
        params.insert("i".to_string(), pv_string(&format!("crash-{i}")));
        let _ = cypher(&proc, "CREATE (n:CrashTest {id: $i})", params).await;
    }

    // Unclean shutdown — SIGKILL, no graceful flush.
    let proc = proc.restart_unclean().await;

    // The server must start and accept a query (not crash with EEXIST).
    // We don't assert node count because memtable may not have been flushed.
    let result = cypher_q(&proc, "MATCH (n:CrashTest) RETURN count(n) AS cnt").await;
    assert!(
        result.is_ok(),
        "crash recovery: server must start after SIGKILL and accept queries; \
         got error: {:?}",
        result.err()
    );
    proc.stop().await;
}

/// A server killed mid-life must never hand out a NodeId that a live node
/// already carries. The identifiers it issued before the kill are in use by
/// committed nodes, so a node created after the restart has to get a new one
/// and leave every existing node in place (a reissued id overwrites a node).
#[tokio::test]
async fn a_crash_never_reissues_a_live_node_id() {
    let proc = CoordinodeProcess::start().await;
    for i in 0u32..5 {
        let mut params = HashMap::new();
        params.insert("i".to_string(), pv_string(&format!("before-{i}")));
        cypher(&proc, "CREATE (n:IdReuse {v: $i})", params)
            .await
            .expect("create before the kill");
    }

    let proc = proc.restart_unclean().await;

    let mut client = proc.application().await;
    client
        .execute_cypher("CREATE (n:IdReuse {v: 'after'})")
        .await
        .expect("create after the restart");

    let rows = client
        .execute_cypher("MATCH (n:IdReuse) RETURN id(n) AS nid, n.v AS v")
        .await
        .expect("read back");
    drop(client);
    let mut values: Vec<String> = rows
        .iter()
        .map(|row| match &row["v"] {
            Value::String(s) => s.clone(),
            other => panic!("unexpected value {other:?}"),
        })
        .collect();
    values.sort();
    assert_eq!(
        values,
        [
            "after", "before-0", "before-1", "before-2", "before-3", "before-4"
        ],
        "every node written before the kill survives and the new one is added"
    );
    let mut ids: Vec<i64> = rows
        .iter()
        .map(|row| match row["nid"] {
            Value::Int(id) => id,
            ref other => panic!("unexpected id {other:?}"),
        })
        .collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), 6, "six distinct ids");
    proc.stop().await;
}

// ── MATCH visibility in FLEXIBLE mode across a restart ────────────────────────

/// After a restart, a node on a FLEXIBLE label must be visible to every read
/// path at once: MATCH with a property filter, a full label scan, and the
/// unique constraint (a duplicate CREATE is refused). A node the constraint
/// sees but MATCH does not is the failure this guards.
#[tokio::test]
async fn flexible_match_visible_after_restart() {
    let proc = CoordinodeProcess::start().await;

    // 1. Create a FLEXIBLE label with one unique declared property.
    create_label(
        &proc,
        "FlexPersist",
        vec![property("key", string_type(), false)],
        SchemaMode::Flexible,
    )
    .await;
    require_unique(&proc, "FlexPersist", "key").await;

    // 2. Create a node with an extra (non-schema) property — exercises FLEXIBLE path.
    let mut client = proc.application().await;
    let params = HashMap::from([("k".to_string(), Value::String("fp-key-1".to_string()))]);
    client
        .execute_cypher_with_params(
            "CREATE (s:FlexPersist {key: $k, extra: 'data'})",
            params.clone(),
        )
        .await
        .expect("create node before restart");

    // Sanity: node is visible before restart.
    let before = client
        .execute_cypher_with_params(
            "MATCH (s:FlexPersist {key: $k}) RETURN count(s) AS cnt",
            params,
        )
        .await
        .expect("match before restart");
    assert_eq!(
        before.first().and_then(|r| r.get("cnt")),
        Some(&Value::Int(1)),
        "sanity: node must be visible before restart"
    );
    drop(client);

    // 3. Restart.
    let proc = proc.restart().await;

    // 4. MATCH with property filter must still find the node.
    let mut params = HashMap::new();
    params.insert("k".to_string(), pv_string("fp-key-1"));
    let match_rows = cypher(
        &proc,
        "MATCH (s:FlexPersist {key: $k}) RETURN count(s) AS cnt",
        params,
    )
    .await
    .expect("match with property filter after restart");
    assert_eq!(
        match_rows.first().and_then(|r| r.get("cnt")).cloned(),
        Some(PropertyValue {
            value: Some(PvKind::IntValue(1))
        }),
        "MATCH with property filter must find node after restart in FLEXIBLE mode. \
         Got: {:?}",
        match_rows
    );

    // 5. Full label scan must also find the node.
    let scan_rows = cypher_q(&proc, "MATCH (s:FlexPersist) RETURN count(s) AS cnt")
        .await
        .expect("label scan after restart");
    assert_eq!(
        scan_rows.first().and_then(|r| r.get("cnt")).cloned(),
        Some(PropertyValue {
            value: Some(PvKind::IntValue(1))
        }),
        "full label scan must find node after restart. Got: {:?}",
        scan_rows
    );

    // 6. CREATE with the same unique key must fail — proves the node truly exists.
    let mut params = HashMap::new();
    params.insert("k".to_string(), pv_string("fp-key-1"));
    let dup = cypher(&proc, "CREATE (s:FlexPersist {key: $k})", params).await;
    assert!(
        dup.is_err(),
        "CREATE with same unique key must fail after restart (unique constraint). \
         Got: Ok: node is query-invisible AND constraint-invisible (data lost entirely)"
    );
    proc.stop().await;
}

/// A unique constraint holds across a crash: the index entry an acknowledged
/// write made is recovered with the write, so a duplicate is still refused.
///
/// A clean stop flushes every tree and cannot tell an entry that was part of
/// the write from one written beside it.
#[tokio::test]
async fn a_unique_constraint_survives_a_crash() {
    let proc = CoordinodeProcess::start().await;
    create_label(
        &proc,
        "CrashUnique",
        vec![property("key", string_type(), false)],
        SchemaMode::Flexible,
    )
    .await;
    require_unique(&proc, "CrashUnique", "key").await;
    cypher_q(&proc, "CREATE (:CrashUnique {key: 'k1'})")
        .await
        .expect("create before the crash");

    let proc = proc.restart_unclean().await;

    let rows = cypher_q(&proc, "MATCH (s:CrashUnique) RETURN count(s) AS cnt")
        .await
        .expect("scan after the crash");
    assert_eq!(
        rows.first().and_then(|r| r.get("cnt")).cloned(),
        Some(PropertyValue {
            value: Some(PvKind::IntValue(1))
        }),
        "the acknowledged node survives the crash"
    );
    let dup = cypher_q(&proc, "CREATE (:CrashUnique {key: 'k1'})").await;
    assert!(
        dup.is_err(),
        "a duplicate of a key written before the crash must be refused"
    );
    proc.stop().await;
}

// ── Acknowledged writes across restarts ───────────────────────────────────────

/// A config that turns over everything a restart recovers from as fast as it
/// can: a Raft snapshot (and the log purge after it) every few entries, small
/// log segments, frequent checkpoints, and the slowest table codec, so flushes
/// are long enough for a stop to land in the middle of one.
const CHURN_CONFIG: &str = "\
client_access: trusted
storage:
  endpoints: []
  compression:
    hot: { codec: zstd, level: 22 }
    cold: { codec: zstd, level: 22 }
  oplog:
    segment_max_entries: 16
raft_snapshot_entries: 8
raft_snapshot_min_interval_secs: 1
checkpoint_enabled: true
checkpoint_interval_secs: 2
";

/// Write sequence number `seq` of `stream` at majority with the journal, the
/// strongest acknowledgement a client can ask for.
async fn write_acked(
    client: &mut coordinode_integration::proto::query::cypher_service_client::CypherServiceClient<
        coordinode_integration::harness::NamedChannel,
    >,
    stream: &str,
    seq: i64,
) -> Result<(), tonic::Status> {
    use coordinode_integration::proto::replication::{
        Journal, WriteConcern, WriteConcernMode, write_concern::W,
    };
    let mut parameters = HashMap::new();
    parameters.insert("stream".to_string(), pv_string(stream));
    parameters.insert(
        "seq".to_string(),
        PropertyValue {
            value: Some(PvKind::IntValue(seq)),
        },
    );
    client
        .execute_cypher(ExecuteCypherRequest {
            query: "CREATE (:Acked {stream: $stream, seq: $seq})".to_string(),
            parameters,
            read_preference: 0,
            read_concern: None,
            write_concern: Some(WriteConcern {
                w: Some(W::Mode(WriteConcernMode::Majority as i32)),
                journal: Journal::Journal as i32,
                timeout_ms: 0,
            }),
            ..Default::default()
        })
        .await
        .map(drop)
}

/// The sequence numbers of `stream` the server holds, found by a label scan
/// (no index can hide a node from it).
async fn stored_seqs(proc: &CoordinodeProcess, stream: &str) -> std::collections::BTreeSet<i64> {
    let mut params = HashMap::new();
    params.insert("stream".to_string(), pv_string(stream));
    cypher(
        proc,
        "MATCH (n:Acked) WITH n WHERE n.stream = $stream RETURN n.seq AS seq",
        params,
    )
    .await
    .expect("read the stream back")
    .iter()
    .map(|row| match row["seq"].value {
        Some(PvKind::IntValue(seq)) => seq,
        ref other => panic!("unexpected seq {other:?}"),
    })
    .collect()
}

/// Every acknowledged sequence number must be stored; a missing one is an
/// acknowledged write the server lost.
fn assert_all_stored(acked: &[i64], stored: &std::collections::BTreeSet<i64>, after: &str) {
    let lost: Vec<i64> = acked
        .iter()
        .copied()
        .filter(|seq| !stored.contains(seq))
        .collect();
    assert!(
        lost.is_empty(),
        "acknowledged writes lost after {after}: {lost:?} (acked {}, stored {})",
        acked.len(),
        stored.len()
    );
}

/// Writes acknowledged at majority with the journal survive every way a
/// server process stops: a clean stop, a kill between writes, and a kill
/// while a write stream is in flight, with Raft snapshots, log purges and
/// checkpoints turning over all the time. A stream observed to lose
/// acknowledged sequence numbers across a container restart is what this
/// guards.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn acknowledged_writes_survive_every_kind_of_stop() {
    let stream = "acked-stream";
    let mut proc = CoordinodeProcess::start_with_config(CHURN_CONFIG).await;
    let mut acked: Vec<i64> = Vec::new();
    let mut next: i64 = 0;

    // Writes between stops: clean stop, then a kill.
    for (round, unclean) in [(0, false), (1, true)] {
        let mut client = proc.cypher_client().await;
        for _ in 0..30 {
            write_acked(&mut client, stream, next)
                .await
                .unwrap_or_else(|e| panic!("write {next} in round {round}: {e}"));
            acked.push(next);
            next += 1;
        }
        drop(client);
        proc = if unclean {
            proc.restart_unclean().await
        } else {
            let proc = proc.restart().await;
            proc.wait_for_leader(std::time::Duration::from_secs(15))
                .await;
            proc
        };
        let stored = stored_seqs(&proc, stream).await;
        assert_all_stored(&acked, &stored, &format!("round {round}"));
    }

    // A kill while a stream is in flight: whatever was acknowledged before
    // the kill must be there after it.
    for round in 0..2 {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let count = std::sync::Arc::new(AtomicUsize::new(0));
        let mut client = proc.cypher_client().await;
        let writer = {
            let count = std::sync::Arc::clone(&count);
            let first = next;
            tokio::spawn(async move {
                let mut written = Vec::new();
                let mut seq = first;
                while write_acked(&mut client, stream, seq).await.is_ok() {
                    written.push(seq);
                    count.store(written.len(), Ordering::Release);
                    seq += 1;
                }
                written
            })
        };
        while count.load(Ordering::Acquire) < 30 + round * 7 {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        proc = proc.restart_unclean().await;
        let written = writer.await.expect("the writer ends at the kill");
        // The write in flight at the kill may have committed unacknowledged;
        // the next round starts past its number.
        next = written.last().map_or(next, |last| last + 1) + 1;
        acked.extend(written);
        let stored = stored_seqs(&proc, stream).await;
        assert_all_stored(
            &acked,
            &stored,
            &format!("an in-flight kill, round {round}"),
        );
    }
    let taken = std::fs::read_dir(proc.data_dir().join("checkpoints"))
        .map_or(0, |checkpoints| checkpoints.count());
    eprintln!("checkpoints on disk after the stops: {taken}");
}

/// A server that turns its log over by itself under load, as
/// [`CHURN_CONFIG`]'s does, and never takes a checkpoint: a kill leaves it
/// its tables and what remains of the log.
const NO_CHECKPOINT_CONFIG: &str = "\
client_access: trusted
storage:
  endpoints: []
  oplog:
    segment_max_entries: 16
raft_snapshot_entries: 64
raft_snapshot_min_interval_secs: 1
checkpoint_enabled: false
";

/// One client's writes: each statement creates a node of its `stream` and
/// increments the stream's tally, so a statement applied twice shows as a
/// tally ahead of its nodes.
#[derive(Debug, Clone)]
struct LoadStream {
    name: String,
    /// The nodes the store must hold, exactly.
    kept: std::collections::BTreeSet<i64>,
    /// The number the next statement writes.
    next: i64,
}

/// The text node `seq` of `stream` is written with.
fn load_value(stream: &str, seq: i64) -> String {
    format!("{stream}-value-{seq}")
}

/// Write statement `seq` of `stream`, acknowledged at majority with the
/// journal.
async fn write_loaded(
    client: &mut coordinode_integration::proto::query::cypher_service_client::CypherServiceClient<
        coordinode_integration::harness::NamedChannel,
    >,
    stream: &str,
    seq: i64,
) -> Result<(), tonic::Status> {
    use coordinode_integration::proto::replication::{
        Journal, WriteConcern, WriteConcernMode, write_concern::W,
    };
    let parameters = HashMap::from([
        ("stream".to_string(), pv_string(stream)),
        (
            "seq".to_string(),
            PropertyValue {
                value: Some(PvKind::IntValue(seq)),
            },
        ),
        ("value".to_string(), pv_string(&load_value(stream, seq))),
    ]);
    client
        .execute_cypher(ExecuteCypherRequest {
            query: "MATCH (t:Tally {stream: $stream}) \
                    CREATE (:Loaded {stream: $stream, seq: $seq, value: $value}) \
                    SET doc_inc(t.data.n, 1)"
                .to_string(),
            parameters,
            write_concern: Some(WriteConcern {
                w: Some(W::Mode(WriteConcernMode::Majority as i32)),
                journal: Journal::Journal as i32,
                timeout_ms: 0,
            }),
            ..Default::default()
        })
        .await
        .map(drop)
}

/// Read `stream` back with an ordinary client: exactly the nodes of its
/// `kept`, each once with its value, with or without the statement the kill
/// left unanswered, and a tally of as many. An unanswered statement found
/// there joins `kept`, so what one start answered must stay the answer.
async fn assert_stream_whole(proc: &CoordinodeProcess, stream: &mut LoadStream, context: &str) {
    let params = HashMap::from([("stream".to_string(), pv_string(&stream.name))]);
    let rows = cypher(
        proc,
        "MATCH (n:Loaded) WHERE n.stream = $stream RETURN n.seq AS seq, n.value AS value",
        params.clone(),
    )
    .await
    .unwrap_or_else(|e| panic!("{context}: read {}: {e}", stream.name));
    let mut found = std::collections::BTreeSet::new();
    for row in &rows {
        let Some(PvKind::IntValue(seq)) = row["seq"].value else {
            panic!(
                "{context}: a node of {} without a number: {row:?}",
                stream.name
            );
        };
        assert_eq!(
            row["value"],
            pv_string(&load_value(&stream.name, seq)),
            "{context}: node {seq} of {}",
            stream.name
        );
        assert!(
            found.insert(seq),
            "{context}: node {seq} of {} is there twice",
            stream.name
        );
    }
    if found.contains(&stream.next) {
        stream.kept.insert(stream.next);
    }
    // Its number is spent either way: a later start may not bring it.
    stream.next += 1;
    let lost: Vec<_> = stream.kept.difference(&found).take(20).collect();
    let foreign: Vec<_> = found.difference(&stream.kept).take(20).collect();
    assert!(
        lost.is_empty() && foreign.is_empty(),
        "{context}: {} keeps {} nodes, {} found; lost {lost:?}, never acknowledged or gone \
         before {foreign:?} (first 20 of each)",
        stream.name,
        stream.kept.len(),
        found.len()
    );
    let tally = cypher(
        proc,
        "MATCH (t:Tally {stream: $stream}) RETURN t.data.n AS n",
        params,
    )
    .await
    .unwrap_or_else(|e| panic!("{context}: tally of {}: {e}", stream.name));
    assert_eq!(tally.len(), 1, "{context}: {tally:?}");
    let counted = match tally[0]["n"].value {
        Some(PvKind::IntValue(n)) => n as f64,
        Some(PvKind::FloatValue(n)) => n,
        ref other => panic!("{context}: the tally of {} is {other:?}", stream.name),
    };
    assert_eq!(
        counted,
        stream.kept.len() as f64,
        "{context}: the tally of {} against its nodes",
        stream.name
    );
}

/// The first index of the oldest segment the server's log still has: above
/// what it began with once the log was cleaned up.
fn oldest_log_index(proc: &CoordinodeProcess) -> Option<u64> {
    oldest_segment(proc, "oplog")
}

/// [`oldest_log_index`] of the log kept under `log` in the data directory.
fn oldest_segment(proc: &CoordinodeProcess, log: &str) -> Option<u64> {
    std::fs::read_dir(proc.data_dir().join(log).join("0"))
        .expect("the log's directory")
        .filter_map(|entry| {
            let name = entry.expect("entry").file_name();
            let index = name
                .to_str()?
                .strip_prefix("oplog-")?
                .strip_suffix(".bin")?;
            index.parse::<u64>().ok()
        })
        .min()
}

/// A server killed with SIGKILL at random moments of a running load, with no
/// checkpoint, loses no acknowledged write and applies none twice. Clients
/// write without a pause and learn of the kill by losing their connection;
/// nothing is flushed, stopped or waited for first. The server starts over the
/// same directory and ordinary clients read it back, again and again. It cleans
/// up the beginning of its log on its own, whatever the kills, and at least one
/// kill follows that.
///
/// `COORDINODE_KILL_FUZZ_SEED` replays a reported run.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_server_killed_under_load_with_no_checkpoint_keeps_every_acknowledged_write() {
    /// The campaign with its checks, within the test runner's limit of two
    /// minutes: giving up here names the seed and ends the server. The
    /// runner's limit ends both where the server is in the test's group.
    const LIMIT: std::time::Duration = std::time::Duration::from_secs(105);

    let seed = std::env::var("COORDINODE_KILL_FUZZ_SEED")
        .map_or_else(|_| rand::random(), |seed| seed.parse().expect("a number"));
    eprintln!("kill under load: seed {seed}");
    if tokio::time::timeout(LIMIT, kill_under_load(seed))
        .await
        .is_err()
    {
        panic!("seed {seed}: the campaign was not over in {LIMIT:?}");
    }
}

/// The campaign of
/// [`a_server_killed_under_load_with_no_checkpoint_keeps_every_acknowledged_write`].
async fn kill_under_load(seed: u64) {
    use rand::{RngExt as _, SeedableRng as _};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    /// No round starts later than this: the last one and its check have the
    /// rest of the campaign's limit.
    const LAST_ROUND_STARTS: Duration = Duration::from_secs(60);
    const CLIENTS: usize = 4;
    /// Statements each client writes before the first round: together above
    /// the thousand entries the log keeps whatever a snapshot holds.
    const WRITTEN_AHEAD: i64 = 300;

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);

    let started = Instant::now();
    let mut proc = CoordinodeProcess::start_for_kills(NO_CHECKPOINT_CONFIG).await;
    let mut streams: Vec<LoadStream> = (0..CLIENTS)
        .map(|client| LoadStream {
            name: format!("client-{client}"),
            kept: std::collections::BTreeSet::new(),
            next: 0,
        })
        .collect();
    for stream in &streams {
        cypher(
            &proc,
            "CREATE (:Tally {stream: $stream, data: {n: 0}})",
            HashMap::from([("stream".to_string(), pv_string(&stream.name))]),
        )
        .await
        .expect("create a tally");
    }
    let began_at = oldest_log_index(&proc).expect("a log segment");

    // More entries than the log keeps behind a snapshot, written as any other
    // and checked with them after every kill.
    let mut seeding = Vec::new();
    for stream in &streams {
        let mut client = proc.cypher_client().await;
        let mut stream = stream.clone();
        seeding.push(tokio::spawn(async move {
            while stream.next < WRITTEN_AHEAD {
                write_loaded(&mut client, &stream.name, stream.next)
                    .await
                    .unwrap_or_else(|e| panic!("write {} ahead: {e}", stream.next));
                stream.kept.insert(stream.next);
                stream.next += 1;
            }
            stream
        }));
    }
    for (stream, seeded) in streams.iter_mut().zip(seeding) {
        *stream = seeded.await.expect("the writes ahead of the kills");
    }

    // Where the log began after each kill.
    let mut begins = Vec::new();
    let mut kills = 0u32;
    let mut acknowledged: usize = streams.iter().map(|stream| stream.kept.len()).sum();
    while started.elapsed() < LAST_ROUND_STARTS {
        let killed = Arc::new(AtomicBool::new(false));
        let writing = Arc::new(tokio::sync::Semaphore::new(0));
        let mut writers = Vec::new();
        for stream in &streams {
            let mut client = proc.cypher_client().await;
            let (killed, writing) = (Arc::clone(&killed), Arc::clone(&writing));
            let mut stream = stream.clone();
            writers.push(tokio::spawn(async move {
                let mut count = 0usize;
                loop {
                    match write_loaded(&mut client, &stream.name, stream.next).await {
                        Ok(()) => {
                            stream.kept.insert(stream.next);
                            stream.next += 1;
                            count += 1;
                            if count == 1 {
                                writing.add_permits(1);
                            }
                        }
                        // The statement `next` names is left unanswered.
                        Err(status) => {
                            let after_the_kill = killed.load(Ordering::Acquire);
                            return (stream, count, after_the_kill, status);
                        }
                    }
                }
            }));
        }
        // Any moment from the load's first acknowledged write on.
        tokio::time::timeout(Duration::from_secs(30), writing.acquire())
            .await
            .unwrap_or_else(|_| panic!("seed {seed}, kill {kills}: no write acknowledged"))
            .expect("the semaphore stays open")
            .forget();
        // Each start begins the wait for a snapshot anew, so one round is long
        // enough for the server to come to it; what it does by then does not
        // move the kill.
        let millis = if kills == 0 { 2_000..6_000 } else { 0..1_500 };
        let delay = Duration::from_millis(rng.random_range(millis));
        tokio::time::sleep(delay).await;

        let context = format!("seed {seed}, kill {kills}, {delay:?} into the load");
        killed.store(true, Ordering::Release);
        proc = proc.restart_unclean().await;
        kills += 1;

        for (stream, writer) in streams.iter_mut().zip(writers) {
            let (written, count, after_the_kill, status) =
                writer.await.expect("the writer ends at the kill");
            assert!(
                after_the_kill,
                "{context}: a write of {} failed before the kill: {status}",
                written.name
            );
            acknowledged += count;
            *stream = written;
            assert_stream_whole(&proc, stream, &context).await;
        }
        assert!(
            !proc.data_dir().join("checkpoints").exists(),
            "{context}: a checkpoint was taken"
        );
        begins.push(oldest_log_index(&proc).expect("a log segment"));
    }
    eprintln!(
        "kill under load: seed {seed}, {kills} kills, {acknowledged} acknowledged writes, all \
         kept once, {:?}; the log began at {began_at}, after each kill at {begins:?}",
        started.elapsed()
    );
    // Each kill fell after its round's first acknowledged write; the second
    // is what checks the first one's writes across another kill.
    assert!(
        kills >= 2,
        "seed {seed}: {kills} kills under load, two are the least"
    );
    // Seen cleaned up before the last kill: at least that kill, and the start
    // after it, met a store whose tables alone hold the log's beginning.
    let before_the_last = &begins[..begins.len() - 1];
    assert!(
        before_the_last.iter().any(|begin| *begin > began_at),
        "seed {seed}: no kill followed a clean-up of the log, which began at {began_at} and \
         after each kill at {begins:?}; the server's lines above tell its snapshots and purges"
    );
    proc.stop().await;
}

/// An index first used in a namespace after the server compacted its
/// member-local journal does not keep the store from opening again. The
/// journal's beginning went once the first namespace's index was read; the
/// records of the second one's index came after it, and the open took the
/// missing beginning for entries that namespace had lost: the server refused
/// to start over data it held whole. Killed every time, so each start seals
/// a segment left incomplete.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_index_first_used_after_a_journal_compaction_leaves_the_store_openable() {
    reopen_after_a_journal_compaction(true).await;
}

/// The same store stopped cleanly every time: each start finds the last
/// segment sealed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_index_first_used_after_a_journal_compaction_outlives_a_clean_stop() {
    reopen_after_a_journal_compaction(false).await;
}

/// A server that takes over a store another start wrote keeps what it
/// acknowledges there itself: indexes it creates and nodes it writes, with
/// the member-local journal compacted between them, are read after its next
/// starts beside the nodes it found. The first start may be another
/// release's: a server that opened its store, took writes for a while and
/// refused the store at its next start made them all unreachable. Killed
/// every time, so each start seals a segment left incomplete.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn writes_into_a_store_taken_over_outlive_a_kill() {
    take_over_write_and_reopen(true).await;
}

/// The same store stopped cleanly every time.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn writes_into_a_store_taken_over_outlive_a_clean_stop() {
    take_over_write_and_reopen(false).await;
}

/// Compacts the member-local journal every 32 entries.
const COMPACTING_CONFIG: &str = "client_access: trusted\n\
    storage:\n  endpoints: []\n  oplog:\n    local_journal_compact_entries: 32\n";

/// The writes one namespace takes to make a compaction of the journal due
/// under [`COMPACTING_CONFIG`], which the first read by a new index runs.
const COMPACTING_WRITES: i64 = 64;

/// Writes too few to make another one due.
const FEW_WRITES: i64 = 3;

/// A server run with `config`, with the namespaces `first` and `second`. This
/// start and every later one is tried once: an open that fails is not hidden
/// by the next.
async fn start_with_namespaces(config: &str) -> CoordinodeProcess {
    let proc = CoordinodeProcess::start_for_kills(config).await;
    let mut admin = proc.application().await;
    for name in ["first", "second"] {
        admin
            .execute_cypher(format!("CREATE NAMESPACE {name}"))
            .await
            .expect("create the namespace");
    }
    proc
}

/// Start the server again over its directory: after a kill when `unclean`,
/// after a stop that ended by itself otherwise.
async fn start_again(proc: CoordinodeProcess, unclean: bool) -> CoordinodeProcess {
    if unclean {
        proc.restart_unclean().await
    } else {
        proc.restart_after_clean_stop().await
    }
}

async fn client_of(proc: &CoordinodeProcess, namespace: &str) -> CoordinodeClient {
    CoordinodeClient::builder(proc.endpoint())
        .namespace(namespace)
        .build()
        .await
        .expect("connect")
}

async fn write_seqs(client: &mut CoordinodeClient, seqs: std::ops::Range<i64>) {
    for seq in seqs {
        client
            .execute_cypher(format!("CREATE (:Acked {{seq: {seq}}})"))
            .await
            .unwrap_or_else(|e| panic!("write {seq}: {e}"));
    }
}

async fn index_acked(client: &mut CoordinodeClient) {
    client
        .execute_cypher("CREATE INDEX acked_seq ON :Acked(seq)")
        .await
        .expect("create the index");
}

/// Node `seq` read by the index.
async fn assert_acked_found(client: &mut CoordinodeClient, seq: i64, when: &str) {
    let rows = client
        .execute_cypher(format!(
            "MATCH (n:Acked {{seq: {seq}}}) RETURN n.seq AS seq"
        ))
        .await
        .expect("read by the sequence number");
    assert_eq!(rows.len(), 1, "node {seq} {when}: {rows:?}");
    assert_eq!(rows[0]["seq"], Value::Int(seq), "{when}");
}

/// Every node of `0..count`, by a label scan.
async fn assert_all_acked(client: &mut CoordinodeClient, count: i64, when: &str) {
    let rows = client
        .execute_cypher("MATCH (n:Acked) RETURN n.seq AS seq")
        .await
        .expect("read every node");
    let mut stored: Vec<i64> = rows
        .iter()
        .map(|row| match row["seq"] {
            Value::Int(seq) => seq,
            ref other => panic!("unexpected seq {other:?}"),
        })
        .collect();
    stored.sort_unstable();
    assert_eq!(stored, (0..count).collect::<Vec<_>>(), "{when}");
}

/// Compact the member-local journal under one namespace's index, use another
/// namespace's first index after it, and read everything acknowledged after
/// each of two stops: kills when `unclean`, clean stops otherwise.
async fn reopen_after_a_journal_compaction(unclean: bool) {
    let mut proc = start_with_namespaces(COMPACTING_CONFIG).await;
    let written = [("first", COMPACTING_WRITES), ("second", FEW_WRITES)];
    for (name, count) in written {
        let mut client = client_of(&proc, name).await;
        index_acked(&mut client).await;
        write_seqs(&mut client, 0..count).await;
        assert_acked_found(&mut client, count - 1, name).await;
    }

    for stop in 1..=2 {
        proc = start_again(proc, unclean).await;
        for (name, count) in written {
            let when = format!("in namespace {name} after stop {stop}, unclean {unclean}");
            let mut client = client_of(&proc, name).await;
            assert_all_acked(&mut client, count, &when).await;
            assert_acked_found(&mut client, count - 1, &when).await;
        }
    }
    proc.stop().await;
}

/// Let one start fill a store without an index, a second create the indexes
/// and write into it across a compaction of the member-local journal, and
/// read what both acknowledged after each of two more: stopped by kills when
/// `unclean`, cleanly otherwise. The first start compacts nothing: a journal
/// another release cut short is refused at the open, before any write.
async fn take_over_write_and_reopen(unclean: bool) {
    let mut proc =
        start_with_namespaces("client_access: trusted\nstorage:\n  endpoints: []\n").await;
    for (name, count) in [("first", COMPACTING_WRITES), ("second", FEW_WRITES)] {
        let mut client = client_of(&proc, name).await;
        write_seqs(&mut client, 0..count).await;
    }
    let began_at = oldest_segment(&proc, "local-journal");
    assert_eq!(began_at, Some(0), "the journal is whole");

    proc.reconfigure(COMPACTING_CONFIG);
    proc = start_again(proc, unclean).await;
    let mut first = client_of(&proc, "first").await;
    assert_all_acked(&mut first, COMPACTING_WRITES, "in the store found").await;
    write_seqs(&mut first, COMPACTING_WRITES..2 * COMPACTING_WRITES).await;
    assert_eq!(
        oldest_segment(&proc, "local-journal"),
        began_at,
        "still whole"
    );
    index_acked(&mut first).await;
    assert_acked_found(&mut first, 2 * COMPACTING_WRITES - 1, "written since").await;
    // No segment left is a compaction no entry has followed yet.
    let oldest = oldest_segment(&proc, "local-journal");
    assert!(
        oldest.is_none_or(|oldest| oldest > 0),
        "the journal is compacted before the second namespace's index: {oldest:?}"
    );
    let mut second = client_of(&proc, "second").await;
    assert_all_acked(&mut second, FEW_WRITES, "in the store found").await;
    index_acked(&mut second).await;
    write_seqs(&mut second, FEW_WRITES..2 * FEW_WRITES).await;
    assert_acked_found(&mut second, 2 * FEW_WRITES - 1, "written since").await;
    drop((first, second));

    for stop in 2..=3 {
        proc = start_again(proc, unclean).await;
        for (name, each) in [("first", COMPACTING_WRITES), ("second", FEW_WRITES)] {
            let when = format!("in namespace {name} after stop {stop}, unclean {unclean}");
            let mut client = client_of(&proc, name).await;
            assert_all_acked(&mut client, 2 * each, &when).await;
            // By the index: each start's first and last node.
            for seq in [0, each - 1, each, 2 * each - 1] {
                assert_acked_found(&mut client, seq, &when).await;
            }
        }
    }
    proc.stop().await;
}

// ── Durable change-stream consumers across a restart ─────────────────────────

use coordinode_integration::proto::replication::{
    AcknowledgeSubscriptionRequest, ChangeBatch, ChangeInterest, ConsumerRetention, NameList,
    StrictRetention, SubscribeRequest, consumer_retention, logical_change,
};

/// A subscription of consumer `id` following :Item nodes: registered anew
/// with strict retention for incarnation 0, resumed otherwise.
fn subscription(id: &str, incarnation: u64) -> SubscribeRequest {
    SubscribeRequest {
        cursor: Vec::new(),
        interest: Some(ChangeInterest {
            labels: Some(NameList {
                names: vec!["Item".to_string()],
            }),
            edge_types: Some(NameList { names: Vec::new() }),
            blobs: false,
        }),
        consumer_id: id.to_string(),
        incarnation,
        retention: Some(ConsumerRetention {
            policy: Some(consumer_retention::Policy::Strict(StrictRetention {})),
        }),
    }
}

/// Read `stream` until a batch holds a node event; that batch.
async fn batch_with_a_node(stream: &mut tonic::Streaming<ChangeBatch>) -> ChangeBatch {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(20);
    loop {
        let batch = tokio::time::timeout_at(deadline, stream.message())
            .await
            .expect("a node event in time")
            .expect("the stream")
            .expect("a batch");
        let has_node = batch.units.iter().any(|u| {
            u.events
                .iter()
                .any(|e| matches!(e.target, Some(logical_change::Target::Node(_))))
        });
        if has_node {
            return batch;
        }
    }
}

/// The ids of the nodes `batch` writes.
fn written_nodes(batch: &ChangeBatch) -> Vec<u64> {
    batch
        .units
        .iter()
        .flat_map(|u| u.events.iter())
        .filter_map(|e| match &e.target {
            Some(logical_change::Target::Node(node)) => Some(node.node_id),
            _ => None,
        })
        .collect()
}

/// A durable consumer registered with a server, its progress acknowledged,
/// resumes the same registration after the server restarts over the same
/// directory in the same mode, and receives the write made after the
/// restart, not the one it acknowledged. The server opens as a group of one
/// whose consumers are served from the group's log: the open takes the
/// registration up again rather than refusing the store that holds it.
#[tokio::test]
async fn a_durable_consumer_resumes_its_registration_after_a_restart() {
    let proc = CoordinodeProcess::start().await;
    cypher_q(&proc, "CREATE NODE TYPE Item WITH (n: INT)")
        .await
        .expect("create the type");
    let mut client = proc.change_stream_client().await;
    let response = client
        .subscribe(subscription("durable", 0))
        .await
        .expect("register");
    let incarnation: u64 = response
        .metadata()
        .get("x-coordinode-consumer-incarnation")
        .expect("the incarnation")
        .to_str()
        .expect("text")
        .parse()
        .expect("a number");
    let mut stream = response.into_inner();
    cypher_q(&proc, "CREATE (:Item {n: 1})")
        .await
        .expect("first write");
    let first = batch_with_a_node(&mut stream).await;
    let acknowledged = written_nodes(&first);
    assert_eq!(acknowledged.len(), 1, "{first:?}");
    client
        .acknowledge_subscription(AcknowledgeSubscriptionRequest {
            consumer_id: "durable".to_string(),
            incarnation,
            cursor: first.cursor.clone(),
        })
        .await
        .expect("acknowledge");
    drop(stream);
    drop(client);

    let proc = proc.restart().await;
    cypher_q(&proc, "CREATE (:Item {n: 2})")
        .await
        .expect("the write after the restart");
    let mut client = proc.change_stream_client().await;
    let mut resumed = client
        .subscribe(subscription("durable", incarnation))
        .await
        .expect("resume the same registration")
        .into_inner();
    let next = batch_with_a_node(&mut resumed).await;
    let written = written_nodes(&next);
    assert_eq!(written.len(), 1, "the next write only: {next:?}");
    assert_ne!(written, acknowledged, "not the acknowledged one again");
    drop(resumed);
    drop(client);
    proc.stop().await;
}
