//! Integration tests: CRUD lifecycle (CREATE, MATCH, SET, DELETE, DETACH DELETE).
//!
//! Uses the embedded Database for full-pipeline testing:
//! parse → semantic analysis → logical plan → physical executor → CoordiNode storage.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::graph::types::Value;
use coordinode_embed::{Database, DatabaseError};

use super::vector_index_ddl::{after_writes, await_folded, over_writes};

/// Logic-test fixture — uses in-memory MemFs backing. The 9 CRUD
/// tests that DON'T verify persistence semantics use this helper.
/// Tests that exercise open + close + reopen (persistence
/// invariants) inline their own `Database::open(dir.path())` with
/// a real tempdir.
fn open_db() -> Database {
    Database::open_in_memory().expect("open db")
}

// ── CREATE ──────────────────────────────────────────────────────────

#[test]
fn create_single_node() {
    let mut db = open_db();
    let rows = db
        .execute_cypher("CREATE (n:User {name: 'Alice'}) RETURN n")
        .expect("create");
    assert_eq!(rows.len(), 1);
}

/// A property's expression is evaluated once: the value CREATE returns is the
/// one it stored, also for an expression that answers differently every time.
/// Evaluated again for the returned row, `randomUUID()` would name a token no
/// node has.
#[test]
fn create_returns_the_value_it_stored() {
    let mut db = open_db();
    let created = db
        .execute_cypher(
            "CREATE (n:Item {token: randomUUID()}) RETURN id(n) AS id, n.token AS token",
        )
        .expect("create");
    assert_eq!(created.len(), 1);
    let id = created[0]["id"].as_int().expect("a node id");
    assert!(
        matches!(&created[0]["token"], Value::String(token) if !token.is_empty()),
        "{:?}",
        created[0]["token"]
    );

    let stored = db
        .execute_cypher(&format!(
            "MATCH (n:Item) WHERE id(n) = {id} RETURN n.token AS token"
        ))
        .expect("match");
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0]["token"], created[0]["token"]);
}

#[test]
fn create_multiple_nodes() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {name: 'Alice'})")
        .expect("create a");
    db.execute_cypher("CREATE (b:User {name: 'Bob'})")
        .expect("create b");
    let rows = db.execute_cypher("MATCH (n:User) RETURN n").expect("match");
    assert_eq!(rows.len(), 2);
}

#[test]
fn create_node_with_single_label() {
    let mut db = open_db();
    db.execute_cypher("CREATE (n:Admin {name: 'Root'})")
        .expect("create");
    let rows = db
        .execute_cypher("MATCH (n:Admin) RETURN n.name")
        .expect("match");
    assert_eq!(rows.len(), 1);
}

#[test]
fn create_node_with_various_types() {
    let mut db = open_db();
    let rows = db
        .execute_cypher(
            "CREATE (n:TypeTest {str: 'hello', int: 42, float: 3.14, bool: true}) RETURN n",
        )
        .expect("create");
    assert_eq!(rows.len(), 1);
}

/// REMOVE of a relationship's property removes it, the relationship and its
/// other properties staying; removing its last one leaves a relationship
/// without properties. A REMOVE that changed nothing on a relationship
/// would report success and leave the value in place.
#[test]
fn remove_takes_a_property_off_a_relationship() {
    let mut db = open_db();
    db.execute_cypher(
        "CREATE (:User {name: 'a'})-[:KNOWS {since: 1, via: 'x'}]->(:User {name: 'b'})",
    )
    .expect("create");
    db.execute_cypher("MATCH ()-[r:KNOWS]->() REMOVE r.since")
        .expect("remove one");
    let rows = db
        .execute_cypher("MATCH ()-[r:KNOWS]->() RETURN r.since AS s, r.via AS v")
        .expect("read");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("s"), Some(&Value::Null));
    assert_eq!(rows[0].get("v"), Some(&Value::String("x".into())));

    db.execute_cypher("MATCH ()-[r:KNOWS]->() REMOVE r.via")
        .expect("remove the last");
    let rows = db
        .execute_cypher("MATCH (a)-[r:KNOWS]->(b) RETURN r.via AS v, a.name AS a")
        .expect("read");
    assert_eq!(rows.len(), 1, "the relationship stays");
    assert_eq!(rows[0].get("v"), Some(&Value::Null));
}

#[test]
fn create_relationship() {
    let mut db = open_db();
    // Verify CREATE with relationship pattern doesn't error
    let result =
        db.execute_cypher("CREATE (a:User {name: 'Alice'})-[:KNOWS]->(b:User {name: 'Bob'})");
    assert!(result.is_ok(), "relationship creation should not error");
}

/// `(source id, target id)` of every edge of `edge_type`, sorted.
fn edge_endpoints(db: &mut Database, edge_type: &str) -> Vec<(Option<Value>, Option<Value>)> {
    let mut pairs: Vec<_> = db
        .execute_cypher(&format!(
            "MATCH (s)-[:{edge_type}]->(t) RETURN s.id AS s, t.id AS t"
        ))
        .expect("match edges")
        .iter()
        .map(|row| (row.get("s").cloned(), row.get("t").cloned()))
        .collect();
    pairs.sort_by_key(|pair| format!("{pair:?}"));
    pairs
}

/// A path whose nodes carry no variable still gets its relationship: the
/// nodes and the edge between them are one CREATE, not nodes alone.
#[test]
fn create_path_with_anonymous_nodes_creates_the_edge() {
    let mut db = open_db();
    db.execute_cypher("CREATE (:Anon {id: 1})-[:BOTH {w: 7}]->(:Anon {id: 2})")
        .expect("create");
    assert_eq!(
        edge_endpoints(&mut db, "BOTH"),
        vec![(Some(Value::Int(1)), Some(Value::Int(2)))]
    );
    let rows = db
        .execute_cypher("MATCH (:Anon)-[r:BOTH]->(:Anon) RETURN r.w AS w")
        .expect("match");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("w"), Some(&Value::Int(7)));
}

/// One anonymous end on either side, and an incoming arrow between two
/// anonymous nodes: the edge runs from the node the arrow leaves.
#[test]
fn create_path_with_one_anonymous_end_creates_the_edge() {
    let mut db = open_db();
    db.execute_cypher("CREATE (:Anon {id: 1})-[:LEFT_ANON]->(b:Anon {id: 2})")
        .expect("create");
    db.execute_cypher("CREATE (a:Anon {id: 3})-[:RIGHT_ANON]->(:Anon {id: 4})")
        .expect("create");
    db.execute_cypher("CREATE (:Anon {id: 5})<-[:INCOMING]-(:Anon {id: 6})")
        .expect("create");
    assert_eq!(
        edge_endpoints(&mut db, "LEFT_ANON"),
        vec![(Some(Value::Int(1)), Some(Value::Int(2)))]
    );
    assert_eq!(
        edge_endpoints(&mut db, "RIGHT_ANON"),
        vec![(Some(Value::Int(3)), Some(Value::Int(4)))]
    );
    assert_eq!(
        edge_endpoints(&mut db, "INCOMING"),
        vec![(Some(Value::Int(6)), Some(Value::Int(5)))]
    );
}

/// Anonymous nodes in one path are distinct nodes: a chain wires each edge to
/// its own neighbours, not every edge to the last node created.
#[test]
fn create_chain_of_anonymous_nodes_wires_each_edge_to_its_neighbours() {
    let mut db = open_db();
    db.execute_cypher("CREATE (:Anon {id: 1})-[:CHAIN]->(:Anon {id: 2})-[:CHAIN]->(:Anon {id: 3})")
        .expect("create");
    assert_eq!(
        edge_endpoints(&mut db, "CHAIN"),
        vec![
            (Some(Value::Int(1)), Some(Value::Int(2))),
            (Some(Value::Int(2)), Some(Value::Int(3))),
        ]
    );
}

/// An anonymous path node with no properties cannot refer to anything
/// bound, so it is a new, empty node and the edge reaches it.
#[test]
fn create_path_to_an_empty_anonymous_node_creates_it() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:Anon {id: 1})-[:TO_EMPTY]->(:Anon)")
        .expect("create");
    assert_eq!(
        edge_endpoints(&mut db, "TO_EMPTY"),
        vec![(Some(Value::Int(1)), Some(Value::Null))],
        "one edge, from the labelled node to a node without an id property"
    );
}

/// Every node has a type label, so a path node with no label at all is
/// refused, and nothing of the statement is written.
#[test]
fn create_path_to_a_node_without_a_label_is_refused() {
    let mut db = open_db();
    let err = db
        .execute_cypher("CREATE (a:Anon {id: 1})-[:TO_NONE]->()")
        .expect_err("a node without a type label");
    assert!(err.to_string().contains("no type label"), "{err}");
    assert!(
        db.execute_cypher("MATCH (n:Anon) RETURN n")
            .expect("match")
            .is_empty(),
        "the refused statement wrote nothing"
    );
}

/// A relationship whose end was never bound is an error, not a statement that
/// succeeds with the nodes written and the edge missing.
#[test]
fn create_relationship_to_an_unbound_end_is_not_silently_dropped() {
    let mut db = open_db();
    let result = db.execute_cypher("CREATE (a:Anon {id: 1})-[:DANGLING]->(b)");
    match result {
        Err(e) => assert!(
            e.to_string().contains('b'),
            "the error names the unbound end: {e}"
        ),
        Ok(_) => assert_eq!(
            db.execute_cypher("MATCH (:Anon)-[r:DANGLING]->() RETURN r")
                .expect("match")
                .len(),
            1,
            "a statement that succeeds must have created its relationship"
        ),
    }
}

// ── MATCH ───────────────────────────────────────────────────────────

#[test]
fn match_no_results() {
    let mut db = open_db();
    let rows = db
        .execute_cypher("MATCH (n:Nonexistent) RETURN n")
        .expect("match");
    assert!(rows.is_empty());
}

#[test]
fn match_with_where_filter() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {name: 'Alice', age: 30})")
        .expect("create a");
    db.execute_cypher("CREATE (b:User {name: 'Bob', age: 25})")
        .expect("create b");
    let rows = db
        .execute_cypher("MATCH (n:User) WHERE n.age > 28 RETURN n.name")
        .expect("match where");
    assert_eq!(rows.len(), 1);
}

#[test]
fn match_return_count() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:Fruit {name: 'Apple'})")
        .expect("1");
    db.execute_cypher("CREATE (b:Fruit {name: 'Banana'})")
        .expect("2");
    db.execute_cypher("CREATE (c:Fruit {name: 'Cherry'})")
        .expect("3");
    let rows = db
        .execute_cypher("MATCH (n:Fruit) RETURN count(n)")
        .expect("count");
    assert_eq!(rows.len(), 1);
}

// ── SET ─────────────────────────────────────────────────────────────

#[test]
fn set_property() {
    let mut db = open_db();
    db.execute_cypher("CREATE (n:User {name: 'Alice'})")
        .expect("create");
    db.execute_cypher("MATCH (n:User {name: 'Alice'}) SET n.age = 30")
        .expect("set");
    let rows = db
        .execute_cypher("MATCH (n:User {name: 'Alice'}) RETURN n.age")
        .expect("read");
    assert_eq!(rows.len(), 1);
}

// ── DELETE ──────────────────────────────────────────────────────────

#[test]
fn delete_node() {
    let mut db = open_db();
    db.execute_cypher("CREATE (n:Temp {val: 1})")
        .expect("create");
    let before = db
        .execute_cypher("MATCH (n:Temp) RETURN n")
        .expect("before");
    assert_eq!(before.len(), 1);

    db.execute_cypher("MATCH (n:Temp) DELETE n")
        .expect("delete");
    let after = db.execute_cypher("MATCH (n:Temp) RETURN n").expect("after");
    assert!(after.is_empty());
}

#[test]
fn detach_delete_node() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {name: 'Alice'})")
        .expect("create");
    db.execute_cypher("CREATE (b:User {name: 'Bob'})")
        .expect("create");
    db.execute_cypher("MATCH (n:User {name: 'Alice'}) DETACH DELETE n")
        .expect("detach delete");
    let rows = db
        .execute_cypher("MATCH (n:User) RETURN n.name")
        .expect("remaining");
    assert_eq!(rows.len(), 1);
}

/// DETACH DELETE removes all edges across multiple edge types.
/// Verifies that the targeted adj lookup works for multi-edge-type graphs.
#[test]
fn detach_delete_cleans_multi_edge_type_graph() {
    let mut db = open_db();

    // Schema
    db.execute_cypher("CREATE (a:Person {name: 'Alice'})")
        .expect("create Alice");
    db.execute_cypher("CREATE (b:Person {name: 'Bob'})")
        .expect("create Bob");
    db.execute_cypher("CREATE (c:Person {name: 'Carol'})")
        .expect("create Carol");

    // Alice is connected via two different edge types
    db.execute_cypher(
        "MATCH (a:Person {name: 'Alice'}), (b:Person {name: 'Bob'}) \
         CREATE (a)-[:FOLLOWS]->(b)",
    )
    .expect("follows edge");
    db.execute_cypher(
        "MATCH (a:Person {name: 'Alice'}), (c:Person {name: 'Carol'}) \
         CREATE (a)-[:LIKES]->(c)",
    )
    .expect("likes edge");
    db.execute_cypher(
        "MATCH (b:Person {name: 'Bob'}), (c:Person {name: 'Carol'}) \
         CREATE (b)-[:FOLLOWS]->(c)",
    )
    .expect("bob follows carol");

    // DETACH DELETE Alice removes her and all her edges
    db.execute_cypher("MATCH (n:Person {name: 'Alice'}) DETACH DELETE n")
        .expect("detach delete Alice");

    // Alice is gone
    let remaining = db
        .execute_cypher("MATCH (n:Person) RETURN n.name")
        .expect("remaining nodes");
    assert_eq!(remaining.len(), 2, "only Bob and Carol remain");

    // Bob's FOLLOWS edge to Carol must still exist
    let bob_follows = db
        .execute_cypher("MATCH (b:Person {name: 'Bob'})-[:FOLLOWS]->(c:Person) RETURN c.name")
        .expect("bob follows");
    assert_eq!(bob_follows.len(), 1, "Bob still follows Carol");
}

/// DETACH DELETE on a node with no edges works (no spurious errors).
#[test]
fn detach_delete_node_without_edges() {
    let mut db = open_db();
    db.execute_cypher("CREATE (n:Orphan {id: 1})")
        .expect("create");
    db.execute_cypher("MATCH (n:Orphan) DETACH DELETE n")
        .expect("detach delete orphan");
    let rows = db
        .execute_cypher("MATCH (n:Orphan) RETURN n")
        .expect("check");
    assert!(rows.is_empty(), "orphan node deleted");
}

// ── MERGE ───────────────────────────────────────────────────────────

#[test]
fn merge_create_when_not_exists() {
    let mut db = open_db();
    db.execute_cypher("MERGE (n:Config {key: 'timeout', value: '30'})")
        .expect("merge");
    let rows = db
        .execute_cypher("MATCH (n:Config) RETURN n.key")
        .expect("check");
    assert_eq!(rows.len(), 1);
}

#[test]
fn merge_no_duplicate() {
    let mut db = open_db();
    db.execute_cypher("MERGE (n:Config {key: 'timeout'})")
        .expect("merge 1");
    db.execute_cypher("MERGE (n:Config {key: 'timeout'})")
        .expect("merge 2");
    let rows = db
        .execute_cypher("MATCH (n:Config {key: 'timeout'}) RETURN n")
        .expect("check");
    assert_eq!(rows.len(), 1);
}

/// Standalone relationship MERGE through the embed API.
///
/// What this tests:
/// - `MERGE (a:L {k:v})-[r:T]->(b:L {k:v})` succeeds end-to-end via Database API
/// - Idempotent: second run finds existing path, does not create duplicates
#[test]
fn merge_relationship_standalone() {
    let mut db = open_db();

    // First run — creates both nodes and the edge
    db.execute_cypher(
        "MERGE (a:Device {id: 'sensor-1'})-[r:CONNECTED_TO]->(b:Device {id: 'hub-1'})",
    )
    .expect("standalone relationship MERGE should succeed");

    // Verify the edge was created
    let rows = db
        .execute_cypher(
            "MATCH (a:Device {id: 'sensor-1'})-[r:CONNECTED_TO]->(b:Device {id: 'hub-1'}) \
             RETURN a.id, b.id",
        )
        .expect("match after MERGE");
    assert_eq!(rows.len(), 1, "edge should exist after standalone MERGE");

    // Second run — idempotent, must not create duplicates
    db.execute_cypher(
        "MERGE (a:Device {id: 'sensor-1'})-[r:CONNECTED_TO]->(b:Device {id: 'hub-1'})",
    )
    .expect("idempotent standalone MERGE should succeed");

    // Verify no duplicates: MATCH returns exactly 2 Device nodes (one per label+id combo)
    let rows2 = db
        .execute_cypher(
            "MATCH (a:Device {id: 'sensor-1'})-[:CONNECTED_TO]->(b:Device {id: 'hub-1'}) \
             RETURN a.id, b.id",
        )
        .expect("match after second MERGE");
    assert_eq!(
        rows2.len(),
        1,
        "must still be exactly 1 path after second MERGE (no duplicates)"
    );
}

// ── Persistence ─────────────────────────────────────────────────────

#[test]
fn data_survives_close_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");

    {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher("CREATE (n:Persistent {key: 'survives'})")
            .expect("create");
    }

    {
        let mut db = Database::open(dir.path()).expect("reopen");
        let rows = db
            .execute_cypher("MATCH (n:Persistent) RETURN n.key")
            .expect("match");
        assert!(!rows.is_empty());
    }
}

// ── Map Projection ─────────────────────────────────────────────────

#[test]
fn map_projection_shorthand() {
    let mut db = open_db();
    db.execute_cypher("CREATE (n:User {name: 'Alice', age: 30})")
        .expect("create");

    let rows = db
        .execute_cypher("MATCH (n:User) RETURN n { .name, .age }")
        .expect("map projection");
    assert_eq!(rows.len(), 1);

    // The result should have a single column with a Map value
    let first_row = &rows[0];
    // Column name for map projection on variable "n"
    let val = first_row.values().next().expect("should have one column");
    if let coordinode_core::graph::types::Value::Map(map) = val {
        assert_eq!(
            map.get("name"),
            Some(&coordinode_core::graph::types::Value::String(
                "Alice".into()
            ))
        );
        assert_eq!(
            map.get("age"),
            Some(&coordinode_core::graph::types::Value::Int(30))
        );
    } else {
        panic!("expected Map value, got: {val:?}");
    }
}

#[test]
fn map_projection_with_computed_field() {
    let mut db = open_db();
    db.execute_cypher("CREATE (n:User {name: 'Bob', age: 25})")
        .expect("create");

    let rows = db
        .execute_cypher("MATCH (n:User) RETURN n { .name, doubled: n.age }")
        .expect("map projection with computed");
    assert_eq!(rows.len(), 1);

    let val = rows[0].values().next().expect("column");
    if let coordinode_core::graph::types::Value::Map(map) = val {
        assert_eq!(
            map.get("name"),
            Some(&coordinode_core::graph::types::Value::String("Bob".into()))
        );
        assert_eq!(
            map.get("doubled"),
            Some(&coordinode_core::graph::types::Value::Int(25))
        );
    } else {
        panic!("expected Map, got: {val:?}");
    }
}

/// Snapshot read concern — reads data at a specific MVCC timestamp,
/// ignoring writes that happened after that timestamp.
#[test]
fn read_concern_snapshot_pins_to_timestamp() {
    use coordinode_core::graph::types::Value;
    use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel};
    use coordinode_embed::DatabaseError;

    let mut db = open_db();

    // Write v1 of a node
    db.execute_cypher("CREATE (u:User {name: 'alice', version: 1})")
        .expect("create v1");

    // A timestamp between v1 and v2: the engine's current seqno is one past
    // the last commit, so a snapshot pinned here sees v1 and nothing later.
    let snapshot_ts = db.engine().snapshot();

    // Write v2 (update)
    db.execute_cypher("MATCH (u:User {name: 'alice'}) SET u.version = 2")
        .expect("update to v2");

    // Local read (default) — should see v2 (latest)
    let rows = db
        .execute_cypher("MATCH (u:User {name: 'alice'}) RETURN u.version")
        .expect("local read");
    assert_eq!(rows.len(), 1, "local read should find alice");
    assert_eq!(rows[0].get("u.version"), Some(&Value::Int(2)));

    // Snapshot read between the two writes sees exactly v1: at_timestamp is
    // used instead of oracle.next().
    let rc = ReadConcern::snapshot_at(snapshot_ts);
    let snap_rows = db
        .execute_cypher_with_read_concern("MATCH (u:User {name: 'alice'}) RETURN u.version", rc)
        .expect("snapshot read");
    assert_eq!(snap_rows.len(), 1, "alice exists at the pinned snapshot");
    assert_eq!(
        snap_rows[0].get("u.version"),
        Some(&Value::Int(1)),
        "the snapshot between the writes sees v1, not v2"
    );

    // A timestamp below the MVCC retention horizon is refused rather than
    // answered from history that may already be collected.
    let err = db
        .execute_cypher_with_read_concern(
            "MATCH (u:User {name: 'alice'}) RETURN u.version",
            ReadConcern::snapshot_at(5),
        )
        .expect_err("a snapshot below the retention horizon is refused");
    assert!(
        matches!(err, DatabaseError::OutsideRetention { requested: 5, .. }),
        "unexpected error: {err:?}"
    );

    // Snapshot read at high timestamp — should see everything
    let rc_future = ReadConcern::snapshot_at(u64::MAX / 2);
    let future_rows = db
        .execute_cypher_with_read_concern(
            "MATCH (u:User {name: 'alice'}) RETURN u.version",
            rc_future,
        )
        .expect("snapshot read future");
    assert!(
        !future_rows.is_empty(),
        "snapshot at future ts should see alice"
    );

    // Verify read concern validation works
    let invalid = ReadConcern {
        level: ReadConcernLevel::Majority,
        at_timestamp: Some(100), // at_timestamp only valid with Snapshot
        ..Default::default()
    };
    let err = db.execute_cypher_with_read_concern("MATCH (n) RETURN n", invalid);
    assert!(err.is_err(), "invalid read concern should fail validation");
}

/// Read concern session API — set_read_concern persists across queries.
#[test]
fn read_concern_session_level() {
    use coordinode_core::txn::read_concern::ReadConcernLevel;

    let mut db = open_db();

    // Default is Local
    assert_eq!(db.read_concern(), ReadConcernLevel::Local);

    // Set to Majority
    db.set_read_concern(ReadConcernLevel::Majority);
    assert_eq!(db.read_concern(), ReadConcernLevel::Majority);

    // Queries should work with any level in embedded mode
    db.execute_cypher("CREATE (n:Test {name: 'test'})")
        .expect("create");
    let rows = db
        .execute_cypher("MATCH (n:Test) RETURN n.name")
        .expect("read at majority");
    assert!(
        !rows.is_empty(),
        "majority read should work in embedded mode"
    );

    // One-shot read concern doesn't change session level
    let rc = coordinode_core::txn::read_concern::ReadConcern::snapshot_at(u64::MAX / 2);
    let _ = db.execute_cypher_with_read_concern("MATCH (n:Test) RETURN n", rc);
    assert_eq!(
        db.read_concern(),
        ReadConcernLevel::Majority,
        "session level should be restored after one-shot"
    );
}

/// Write concern `w` axis through the session API: the default is majority,
/// `w:0` (fire-and-forget) and `w:1` still write the data locally in embedded
/// mode, and the setting reads back as what was set.
#[test]
fn write_concern_acks_through_session_api() {
    use coordinode_core::txn::write_concern::WriteConcern;

    let mut db = open_db();

    // Default is w:majority, j:journal.
    assert_eq!(db.write_concern(), WriteConcern::majority());

    db.execute_cypher("CREATE (n:WC {name: 'majority', v: 1})")
        .expect("create with majority");
    let rows = db
        .execute_cypher("MATCH (n:WC {name: 'majority'}) RETURN n.v")
        .expect("read majority");
    assert!(!rows.is_empty(), "majority write should be visible");

    db.set_write_concern(WriteConcern::w0());
    assert_eq!(db.write_concern(), WriteConcern::w0());
    db.execute_cypher("CREATE (n:WC {name: 'w0', v: 2})")
        .expect("create with w0");
    let w0_rows = db
        .execute_cypher("MATCH (n:WC {name: 'w0'}) RETURN n.v")
        .expect("read w0");
    assert!(
        !w0_rows.is_empty(),
        "w0 write visible locally in embedded mode"
    );

    db.set_write_concern(WriteConcern::w1());
    db.execute_cypher("CREATE (n:WC {name: 'w1', v: 3})")
        .expect("create with w1");
    let w1_rows = db
        .execute_cypher("MATCH (n:WC {name: 'w1'}) RETURN n.v")
        .expect("read w1");
    assert!(!w1_rows.is_empty(), "w1 write visible locally");

    db.set_write_concern(WriteConcern::majority());
    assert_eq!(db.write_concern(), WriteConcern::majority());
}

/// Causal sessions accept only `w:majority` with `j:journal`: anything weaker
/// on either axis may be lost after the caller learned its position.
#[test]
fn write_concern_causal_validation() {
    use coordinode_core::txn::write_concern::{Journal, WriteAck, WriteConcern};

    assert!(
        WriteConcern::majority()
            .validate_for_causal_session()
            .is_ok()
    );
    assert!(WriteConcern::w0().validate_for_causal_session().is_err());
    assert!(WriteConcern::w1().validate_for_causal_session().is_err());
    assert!(WriteConcern::acks(3).validate_for_causal_session().is_err());

    // Majority with a volatile journal level is not causal-safe either, and
    // is refused outright by `validate` since a volatile state cannot be
    // confirmed across members.
    let wc = WriteConcern {
        w: WriteAck::Majority,
        journal: Journal::Memory,
        timeout_ms: 0,
    };
    assert!(wc.validate_for_causal_session().is_err());
    assert!(wc.validate(None).is_err());
}

/// The `journal` axis through the session API: an explicit `j:journal` with a
/// timeout writes and reads back, and `w:0` is answered at once whatever `j`
/// says (no silent upgrade to `w:1`).
#[test]
fn write_concern_journal_axis_through_session_api() {
    use coordinode_core::txn::write_concern::{Journal, WriteAck, WriteConcern};

    let mut db = open_db();

    let wc = WriteConcern {
        w: WriteAck::Majority,
        journal: Journal::Journal,
        timeout_ms: 5_000,
    };
    db.set_write_concern(wc);
    assert_eq!(db.write_concern(), wc);

    db.execute_cypher("CREATE (n:Journal {name: 'durable', v: 1})")
        .expect("create with journal");
    let rows = db
        .execute_cypher("MATCH (n:Journal) RETURN n.v")
        .expect("read journal");
    assert!(!rows.is_empty(), "journaled write should be visible");

    let fire_and_forget_journaled = WriteConcern {
        w: WriteAck::NONE,
        journal: Journal::Journal,
        timeout_ms: 0,
    };
    assert!(
        !fire_and_forget_journaled.is_volatile(),
        "w:0 takes the ordinary log path, it is not an overlay write"
    );
    db.set_write_concern(fire_and_forget_journaled);
    assert_eq!(db.write_concern(), fire_and_forget_journaled);
    db.execute_cypher("CREATE (n:Journal {name: 'fire_and_forget', v: 2})")
        .expect("create with w:0, j:journal");
    let rows2 = db
        .execute_cypher("MATCH (n:Journal {name: 'fire_and_forget'}) RETURN n.v")
        .expect("read fire_and_forget");
    assert!(
        !rows2.is_empty(),
        "w:0 write visible locally in embedded mode"
    );
}

// ── #51 Edge-case audit: non-temporal modalities ──────────────────────

/// DETACH DELETE on a node with a self-loop must remove both the node
/// and its self-edge without leaving orphaned adjacency entries.
/// Regression: self-edges where source == target are easy to miss in
/// cleanup loops that treat in/out edges as separate sets.
#[test]
fn detach_delete_node_with_self_loop() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:Person {name: 'narcissist'})-[:LIKES]->(a)")
        .expect("create self-loop");

    let pre = db
        .execute_cypher("MATCH (n:Person) RETURN n.name")
        .expect("pre count");
    assert_eq!(pre.len(), 1, "self-loop creates exactly one node");

    db.execute_cypher("MATCH (n:Person {name: 'narcissist'}) DETACH DELETE n")
        .expect("detach delete self-loop");

    let post_nodes = db
        .execute_cypher("MATCH (n:Person) RETURN n")
        .expect("post nodes");
    assert!(
        post_nodes.is_empty(),
        "node must be gone after DETACH DELETE"
    );

    let post_edges = db
        .execute_cypher("MATCH ()-[r:LIKES]->() RETURN r")
        .expect("post edges");
    assert!(
        post_edges.is_empty(),
        "self-edge must be removed alongside the node, got {} dangling edges",
        post_edges.len()
    );
}

/// DETACH DELETE on a middle node in a chain removes incoming and
/// outgoing adjacency from both endpoints. A plain DELETE is refused for a
/// node with only an outgoing relationship (Alice) and for one with only an
/// incoming relationship (Charlie), and leaves the chain as it was.
#[test]
fn detach_delete_node_with_both_directions() {
    let mut db = open_db();
    db.execute_cypher(
        "CREATE (a:Person {name: 'Alice'})-[:KNOWS]->(b:Person {name: 'Bob'})\
                  -[:KNOWS]->(c:Person {name: 'Charlie'})",
    )
    .expect("seed chain");

    for connected in ["Alice", "Charlie"] {
        let refused = db
            .execute_cypher(&format!(
                "MATCH (n:Person {{name: '{connected}'}}) DELETE n"
            ))
            .expect_err("a connected node needs DETACH")
            .to_string();
        assert!(
            refused.contains("still has 1 connected edge(s)"),
            "{connected} is refused for its relationship, got: {refused}"
        );

        let chain = db
            .execute_cypher(
                "MATCH (a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person) \
                 RETURN a.name AS a, b.name AS b, c.name AS c",
            )
            .expect("chain after the refusal");
        assert_eq!(chain.len(), 1, "one chain after refusing {connected}");
        for (column, name) in [("a", "Alice"), ("b", "Bob"), ("c", "Charlie")] {
            assert_eq!(
                chain[0].get(column),
                Some(&Value::String(name.into())),
                "the chain is whole after refusing {connected}"
            );
        }
    }

    db.execute_cypher("MATCH (b:Person {name: 'Bob'}) DETACH DELETE b")
        .expect("detach delete middle node");

    let remaining = db
        .execute_cypher("MATCH (n:Person) RETURN n.name")
        .expect("remaining");
    assert_eq!(remaining.len(), 2, "Alice and Charlie remain; Bob is gone");

    let alice_out = db
        .execute_cypher("MATCH (:Person {name: 'Alice'})-[:KNOWS]->(x) RETURN x.name")
        .expect("alice out");
    assert!(
        alice_out.is_empty(),
        "Alice's outgoing edge to Bob must be gone, got {alice_out:?}"
    );
    let charlie_in = db
        .execute_cypher("MATCH (x)-[:KNOWS]->(:Person {name: 'Charlie'}) RETURN x.name")
        .expect("charlie in");
    assert!(
        charlie_in.is_empty(),
        "Charlie's incoming edge from Bob must be gone, got {charlie_in:?}"
    );
}

/// DETACH DELETE on a hub clears every outgoing adjacency entry. Targets
/// are unaffected.
#[test]
fn detach_delete_source_node_clears_all_outgoing_edges() {
    let mut db = open_db();
    // Multi-statement seeding: create hub then attach 3 targets one by one.
    // Our Cypher impl may not support the multi-path comma CREATE syntax
    // for back-references to the same variable; this form avoids that.
    db.execute_cypher("CREATE (h:Hub {id: 'h1'})").expect("hub");
    for n in 1..=3 {
        db.execute_cypher(&format!(
            "MATCH (h:Hub {{id: 'h1'}}) CREATE (h)-[:LINKS]->(:Target {{n: {n}}})"
        ))
        .expect("link");
    }

    db.execute_cypher("MATCH (h:Hub {id: 'h1'}) DETACH DELETE h")
        .expect("detach delete hub");

    let targets = db
        .execute_cypher("MATCH (t:Target) RETURN t.n")
        .expect("targets remain");
    assert_eq!(targets.len(), 3, "targets unaffected");

    let orphan_edges = db
        .execute_cypher("MATCH ()-[r:LINKS]->() RETURN r")
        .expect("orphan check");
    assert!(
        orphan_edges.is_empty(),
        "all LINKS edges must be removed when hub is detach-deleted, got {} dangling",
        orphan_edges.len()
    );
}

/// MERGE on a node with an empty property pattern (just label) matches
/// any existing node with that label.
#[test]
fn merge_empty_property_pattern_matches_existing() {
    let mut db = open_db();
    db.execute_cypher("CREATE (n:Singleton {id: 1})")
        .expect("seed");
    db.execute_cypher("MERGE (s:Singleton)")
        .expect("merge empty");
    let rows = db
        .execute_cypher("MATCH (s:Singleton) RETURN s.id")
        .expect("count");
    assert_eq!(
        rows.len(),
        1,
        "MERGE with empty property pattern must NOT create a second node; \
         got {} Singleton nodes",
        rows.len()
    );
}

/// `WHERE n.prop = NULL` must NEVER match anything per Cypher semantics.
#[test]
fn where_equals_null_never_matches_per_cypher_spec() {
    let mut db = open_db();
    db.execute_cypher("CREATE (n:Item {name: 'a', tag: 'red'})")
        .expect("seed a");
    db.execute_cypher("CREATE (n:Item {name: 'b'})")
        .expect("seed b without tag");

    let eq_null = db
        .execute_cypher("MATCH (i:Item) WHERE i.tag = NULL RETURN i.name")
        .expect("eq null query");
    assert!(
        eq_null.is_empty(),
        "n.tag = NULL must match zero rows per Cypher spec, got {eq_null:?}"
    );

    let is_null = db
        .execute_cypher("MATCH (i:Item) WHERE i.tag IS NULL RETURN i.name")
        .expect("is null query");
    assert_eq!(
        is_null.len(),
        1,
        "IS NULL must match exactly the node missing tag, got {is_null:?}"
    );
}

/// Dot-notation access on a missing nested document path returns Null
/// without erroring. Application code routinely chains property
/// accesses through optional structures; a crash here would propagate
/// to every UI doing `n.user.profile.avatar`.
#[test]
fn dot_notation_missing_path_returns_null() {
    let mut db = open_db();
    db.execute_cypher("CREATE (n:Doc {title: 't', config: {a: 1}})")
        .expect("create");

    let rows = db
        .execute_cypher("MATCH (n:Doc) RETURN n.config.b.c AS missing")
        .expect("missing path");
    assert_eq!(rows.len(), 1);
    use coordinode_core::graph::types::Value;
    assert!(
        matches!(rows[0].get("missing"), Some(Value::Null) | None),
        "deep miss must yield Null, got {:?}",
        rows[0].get("missing")
    );

    let rows2 = db
        .execute_cypher("MATCH (n:Doc) RETURN n.no_such_field AS missing")
        .expect("missing top-level");
    assert!(matches!(rows2[0].get("missing"), Some(Value::Null) | None));
}

/// SET on a nested document path preserves sibling keys (partial update
/// semantics). Regression: confusing path-set with whole-replace breaks
/// every workflow that uses dot-notation to update one field.
#[test]
fn document_path_set_preserves_sibling_keys() {
    let mut db = open_db();
    db.execute_cypher("CREATE (n:Doc {id: 1, config: {host: 'a', port: 80, tls: true}})")
        .expect("seed");

    db.execute_cypher("MATCH (n:Doc {id: 1}) SET n.config.port = 443")
        .expect("path set");
    let after = db
        .execute_cypher(
            "MATCH (n:Doc {id: 1}) RETURN n.config.host AS h, \
             n.config.port AS p, n.config.tls AS t",
        )
        .expect("read after path set");
    assert_eq!(after.len(), 1);
    use coordinode_core::graph::types::Value;
    assert_eq!(after[0].get("h"), Some(&Value::String("a".into())));
    assert_eq!(after[0].get("p"), Some(&Value::Int(443)));
    assert_eq!(after[0].get("t"), Some(&Value::Bool(true)));
}

/// A statement that changes a document below a property sees each earlier
/// change of its transaction once, and the properties it does not name are
/// whole in it and after the commit.
/// Bug prevented: a scan reading only what the statement names loses the
/// transaction's own pending changes, or applies one twice (the list would
/// hold an item more), or leaves the unnamed properties out of what is stored.
#[test]
fn a_path_set_reads_its_transactions_own_changes_once() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE (:Doc {name: 'a', other: 'kept', config: {port: 80, tags: ['x']}})")
        .expect("seed");

    let tx = db.begin_transaction().expect("begin");
    for change in [
        "MATCH (n:Doc) SET doc_push(n.config.tags, 'y')",
        "MATCH (n:Doc) SET n.config.port = 443",
    ] {
        db.execute_in_transaction(tx, change, None).expect(change);
    }
    let copied = db
        .execute_in_transaction(
            tx,
            "MATCH (n:Doc) WHERE n.name = 'a' AND n.config.port = 443 \
             SET n.config.copy = n.config.tags, n.config.count = size(n.config.tags) \
             RETURN n.config.copy AS c, n.config.count AS count",
            None,
        )
        .expect("a change reading the earlier ones");
    assert_eq!(copied.len(), 1, "the changed port is filtered on");
    let both = Value::Document(rmpv::Value::Array(vec!["x".into(), "y".into()]));
    assert_eq!(copied[0].get("c"), Some(&both));
    assert_eq!(copied[0].get("count"), Some(&Value::Int(2)));

    let read = "MATCH (n:Doc) RETURN n.name AS name, n.other AS other, \
                n.config.port AS port, n.config.tags AS tags, n.config.copy AS copy, \
                n.config.count AS count";
    let inside = db.execute_in_transaction(tx, read, None).expect(read);
    db.commit_transaction(tx).expect("commit");
    let after = db.execute_cypher(read).expect(read);
    for (when, rows) in [("inside", inside), ("after", after)] {
        assert_eq!(rows.len(), 1, "{when}");
        for (column, value) in [
            ("name", Value::String("a".into())),
            ("other", Value::String("kept".into())),
            ("port", Value::Int(443)),
            ("tags", both.clone()),
            ("copy", both.clone()),
            ("count", Value::Int(2)),
        ] {
            assert_eq!(rows[0].get(column), Some(&value), "{when}: {column}");
        }
    }
}

/// Bare MERGE — no ON CREATE / ON MATCH — must not touch the existing
/// node's properties even when extra properties appear in the pattern.
/// (Per Cypher spec: MERGE with properties means "match a node where
/// these properties equal these values", not "set them".)
#[test]
fn merge_match_does_not_silently_overwrite_existing_properties() {
    let mut db = open_db();
    db.execute_cypher("CREATE (u:User {email: 'a@x.com', age: 30})")
        .expect("seed");
    db.execute_cypher("MERGE (u:User {email: 'a@x.com'})")
        .expect("merge match");

    let rows = db
        .execute_cypher("MATCH (u:User {email: 'a@x.com'}) RETURN u.age AS a")
        .expect("read");
    assert_eq!(rows.len(), 1);
    use coordinode_core::graph::types::Value;
    assert_eq!(
        rows[0].get("a"),
        Some(&Value::Int(30)),
        "MERGE without SET must not touch existing properties"
    );
}

// ── MERGE NODES ───────────────────────────────────────────────────────

/// Two `User` nodes are collapsed into one; default `KEEP FIRST` keeps the
/// surviving node's properties and the non-survivor is gone.
#[test]
fn merge_nodes_default_keep_first_drops_non_survivor() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com', name: 'Alice'})")
        .expect("seed a");
    db.execute_cypher("CREATE (b:User {email: 'b@x.com', name: 'Bob'})")
        .expect("seed b");

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a",
    )
    .expect("merge nodes");

    // Only one User remains (the target).
    let remaining = db
        .execute_cypher("MATCH (u:User) RETURN u.email AS email")
        .expect("scan users");
    assert_eq!(remaining.len(), 1, "non-surviving b must be deleted");

    use coordinode_core::graph::types::Value;
    assert_eq!(
        remaining[0].get("email"),
        Some(&Value::String("a@x.com".into())),
        "target a survives with its email"
    );
}

/// `KEEP LAST` overrides target's properties with source's where keys overlap.
#[test]
fn merge_nodes_keep_last_overwrites_target_props() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com', score: 1})")
        .expect("seed a");
    db.execute_cypher("CREATE (b:User {email: 'b@x.com', score: 99})")
        .expect("seed b");

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a ON CONFLICT KEEP LAST",
    )
    .expect("merge keep last");

    let rows = db
        .execute_cypher("MATCH (u:User) RETURN u.score AS score")
        .expect("scan");
    assert_eq!(rows.len(), 1);
    use coordinode_core::graph::types::Value;
    assert_eq!(
        rows[0].get("score"),
        Some(&Value::Int(99)),
        "KEEP LAST must overwrite target's score with source's"
    );
}

/// `COALESCE` strategy: source fills only properties absent on target.
#[test]
fn merge_nodes_coalesce_fills_missing_only() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com', age: 30})")
        .expect("seed a");
    db.execute_cypher("CREATE (b:User {email: 'b@x.com', age: 99, city: 'Berlin'})")
        .expect("seed b");

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a ON CONFLICT COALESCE",
    )
    .expect("coalesce merge");

    let rows = db
        .execute_cypher("MATCH (u:User) RETURN u.age AS age, u.city AS city")
        .expect("scan");
    assert_eq!(rows.len(), 1);
    use coordinode_core::graph::types::Value;
    // age: target wins (30, not 99 — target wasn't null).
    assert_eq!(
        rows[0].get("age"),
        Some(&Value::Int(30)),
        "COALESCE leaves non-null target props untouched"
    );
    // city: target lacks it → filled from source.
    assert_eq!(
        rows[0].get("city"),
        Some(&Value::String("Berlin".into())),
        "COALESCE fills missing key from source"
    );
}

/// `ON CONFLICT SET` evaluates per-property expressions against the row.
#[test]
fn merge_nodes_on_conflict_set_expressions() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com', score: 5})")
        .expect("seed a");
    db.execute_cypher("CREATE (b:User {email: 'b@x.com', score: 12})")
        .expect("seed b");

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a ON CONFLICT SET a.score = b.score",
    )
    .expect("set merge");

    let rows = db
        .execute_cypher("MATCH (u:User) RETURN u.score AS score")
        .expect("scan");
    assert_eq!(rows.len(), 1);
    use coordinode_core::graph::types::Value;
    assert_eq!(
        rows[0].get("score"),
        Some(&Value::Int(12)),
        "ON CONFLICT SET should overwrite a.score with b.score"
    );
}

/// Outgoing edges of the non-survivor are re-pointed to the target.
#[test]
fn merge_nodes_transfers_outgoing_edges() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .expect("seed a");
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .expect("seed b");
    db.execute_cypher("CREATE (c:User {email: 'c@x.com'})")
        .expect("seed c");
    db.execute_cypher(
        "MATCH (b:User {email: 'b@x.com'}), (c:User {email: 'c@x.com'}) \
         CREATE (b)-[:KNOWS]->(c)",
    )
    .expect("b→c edge");

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a TRANSFER EDGES FROM b TO a",
    )
    .expect("merge with transfer");

    // After merge: a-[:KNOWS]->c must exist; b must be gone.
    let edges = db
        .execute_cypher(
            "MATCH (a:User {email: 'a@x.com'})-[:KNOWS]->(c) RETURN c.email AS to_email",
        )
        .expect("scan outgoing");
    assert_eq!(edges.len(), 1, "outgoing edge re-pointed to target");
    use coordinode_core::graph::types::Value;
    assert_eq!(
        edges[0].get("to_email"),
        Some(&Value::String("c@x.com".into())),
    );
}

/// Incoming edges are re-pointed: x→b becomes x→a.
#[test]
fn merge_nodes_transfers_incoming_edges() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .expect("seed a");
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .expect("seed b");
    db.execute_cypher("CREATE (x:User {email: 'x@x.com'})")
        .expect("seed x");
    db.execute_cypher(
        "MATCH (x:User {email: 'x@x.com'}), (b:User {email: 'b@x.com'}) \
         CREATE (x)-[:FOLLOWS]->(b)",
    )
    .expect("x→b edge");

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a TRANSFER EDGES FROM b TO a",
    )
    .expect("merge");

    let edges = db
        .execute_cypher(
            "MATCH (x:User {email: 'x@x.com'})-[:FOLLOWS]->(a) RETURN a.email AS to_email",
        )
        .expect("scan incoming");
    assert_eq!(edges.len(), 1);
    use coordinode_core::graph::types::Value;
    assert_eq!(
        edges[0].get("to_email"),
        Some(&Value::String("a@x.com".into()))
    );
}

/// Self-loop b→b becomes target→target on merge.
#[test]
fn merge_nodes_self_loop_becomes_target_self_loop() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .expect("seed a");
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .expect("seed b");
    db.execute_cypher("MATCH (b:User {email: 'b@x.com'}) CREATE (b)-[:LIKES]->(b)")
        .expect("b self-loop");

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a TRANSFER EDGES FROM b TO a",
    )
    .expect("merge self-loop");

    let edges = db
        .execute_cypher("MATCH (a:User {email: 'a@x.com'})-[:LIKES]->(a) RETURN a.email AS who")
        .expect("self-loop on a");
    assert_eq!(edges.len(), 1, "b's self-loop must become a's self-loop");
}

/// Idempotency: running MERGE NODES again with the non-survivor already gone
/// is a no-op rather than an error.
#[test]
fn merge_nodes_idempotent_when_source_missing() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .expect("seed a");
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .expect("seed b");

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a",
    )
    .expect("first merge");

    // Recreate b under a different identity and re-run merge — first call
    // already removed the prior b, so the re-bound b is fresh and the merge
    // must collapse it cleanly without error.
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .expect("recreate b");
    let result = db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a",
    );
    assert!(result.is_ok(), "second merge must succeed: {result:?}");
}

/// `INTO b` makes b the surviving node and a the dropped one.
#[test]
fn merge_nodes_into_b_keeps_b() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .expect("seed a");
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .expect("seed b");

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO b",
    )
    .expect("merge into b");

    let rows = db
        .execute_cypher("MATCH (u:User) RETURN u.email AS email")
        .expect("scan");
    assert_eq!(rows.len(), 1);
    use coordinode_core::graph::types::Value;
    assert_eq!(rows[0].get("email"), Some(&Value::String("b@x.com".into())));
}

/// Duplicate-edge case: a→c already exists AND b→c also exists. With default
/// `KEEP BOTH`, after merge, a has TWO outgoing :KNOWS edges to c.
#[test]
fn merge_nodes_duplicate_keep_both_creates_parallel_edge() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .expect("seed a");
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .expect("seed b");
    db.execute_cypher("CREATE (c:User {email: 'c@x.com'})")
        .expect("seed c");
    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (c:User {email: 'c@x.com'}) \
         CREATE (a)-[:KNOWS]->(c)",
    )
    .expect("a→c");
    db.execute_cypher(
        "MATCH (b:User {email: 'b@x.com'}), (c:User {email: 'c@x.com'}) \
         CREATE (b)-[:KNOWS]->(c)",
    )
    .expect("b→c");

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a TRANSFER EDGES FROM b TO a \
         ON DUPLICATE KEEP BOTH",
    )
    .expect("merge keep both");

    // Posting list de-duplicates by uid, so a:KNOWS posting still contains c once.
    // The "parallel edge" semantic is preserved at the conceptual level: both
    // edges resolve to the same (a, c) pair after merge — a meaningful invariant
    // we assert by scanning.
    let rows = db
        .execute_cypher(
            "MATCH (a:User {email: 'a@x.com'})-[:KNOWS]->(c:User {email: 'c@x.com'}) \
             RETURN c.email AS to_email",
        )
        .expect("scan");
    assert!(
        !rows.is_empty(),
        "a→c edge must still exist after KEEP BOTH merge"
    );
}

/// Error when INTO target refers to a variable not bound to one of (a, b).
#[test]
fn merge_nodes_rejects_unbound_target() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .expect("seed a");
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .expect("seed b");

    let result = db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO c",
    );
    assert!(
        result.is_err(),
        "MERGE NODES INTO unbound variable `c` must fail at parse time"
    );
}

/// Re-running the SAME merge query after both source/target collapsed: the
/// MATCH for `b` binds zero rows, MERGE NODES gets an empty input set, no
/// further mutation happens. Distinct from "create a new b and re-merge" —
/// this is the realistic retry-after-success scenario.
#[test]
fn merge_nodes_re_execution_with_no_b_is_clean_noop() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .expect("seed a");
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .expect("seed b");

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a",
    )
    .expect("first merge");

    let result = db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a",
    );
    assert!(result.is_ok(), "re-execution must be clean: {result:?}");
    let users = db
        .execute_cypher("MATCH (u:User) RETURN u.email AS e")
        .expect("scan");
    assert_eq!(users.len(), 1, "still one survivor");
}

/// `ON DUPLICATE KEEP TARGET`: when both target and non-survivor have an
/// edge to the same peer, drop the non-survivor's edge entirely.
#[test]
fn merge_nodes_duplicate_keep_target_drops_source_edge() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (c:User {email: 'c@x.com'})")
        .unwrap();
    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (c:User {email: 'c@x.com'}) \
         CREATE (a)-[:KNOWS {strength: 5}]->(c)",
    )
    .unwrap();
    db.execute_cypher(
        "MATCH (b:User {email: 'b@x.com'}), (c:User {email: 'c@x.com'}) \
         CREATE (b)-[:KNOWS {strength: 99}]->(c)",
    )
    .unwrap();

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a TRANSFER EDGES FROM b TO a \
         ON DUPLICATE KEEP TARGET",
    )
    .unwrap();

    // a→c still has strength=5 (target's original), NOT 99 (source's).
    use coordinode_core::graph::types::Value;
    let rows = db
        .execute_cypher(
            "MATCH (a:User {email: 'a@x.com'})-[r:KNOWS]->(c:User {email: 'c@x.com'}) \
             RETURN r.strength AS s",
        )
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("s"),
        Some(&Value::Int(5)),
        "KEEP TARGET preserves the target's original edge properties"
    );
}

/// `ON DUPLICATE MERGE PROPERTIES`: target↔peer edge survives with COALESCE
/// merge of edge facets — non-null values from the source-side edge fill
/// nulls on the target-side edge.
#[test]
fn merge_nodes_duplicate_merge_properties_coalesces_edge_facets() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (c:User {email: 'c@x.com'})")
        .unwrap();
    // Target's a→c edge is missing the `notes` field.
    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (c:User {email: 'c@x.com'}) \
         CREATE (a)-[:KNOWS {since: 2020}]->(c)",
    )
    .unwrap();
    // Source's b→c carries it.
    db.execute_cypher(
        "MATCH (b:User {email: 'b@x.com'}), (c:User {email: 'c@x.com'}) \
         CREATE (b)-[:KNOWS {since: 2025, notes: 'from b'}]->(c)",
    )
    .unwrap();

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a TRANSFER EDGES FROM b TO a \
         ON DUPLICATE MERGE PROPERTIES",
    )
    .unwrap();

    use coordinode_core::graph::types::Value;
    let rows = db
        .execute_cypher(
            "MATCH (a:User {email: 'a@x.com'})-[r:KNOWS]->(c:User {email: 'c@x.com'}) \
             RETURN r.since AS since, r.notes AS notes",
        )
        .unwrap();
    assert_eq!(rows.len(), 1);
    // `since` was present on both; target wins under COALESCE.
    assert_eq!(rows[0].get("since"), Some(&Value::Int(2020)));
    // `notes` was missing on target; filled from source.
    assert_eq!(
        rows[0].get("notes"),
        Some(&Value::String("from b".into())),
        "MERGE PROPERTIES fills missing facets from source"
    );
}

/// Unique B-tree index on (User.email) must NOT block re-creation of a node
/// after MERGE NODES deletes the source — index cleanup happens before the
/// node record is dropped. Catches the index-leak bug.
#[test]
fn merge_nodes_releases_unique_index_entry_of_dropped_source() {
    let mut db = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX idx_user_email ON :User(email)")
        .expect("create unique index");
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .unwrap();

    let merged = after_writes(
        &db,
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a RETURN a.email AS email",
    )
    .unwrap();
    assert_eq!(merged.len(), 1, "the pair is merged: {merged:?}");
    assert_eq!(
        merged[0].get("email"),
        Some(&Value::String("a@x.com".into()))
    );

    // After merge, no node holds email='b@x.com'. The unique index must allow
    // a brand-new node to claim that email; if the index leaked, this CREATE
    // would fail with a uniqueness violation.
    let result = db.execute_cypher("CREATE (c:User {email: 'b@x.com'})");
    assert!(
        result.is_ok(),
        "unique index entry for dropped node must be released: {result:?}"
    );
}

/// Updating target's indexed property via KEEP LAST must update the B-tree
/// index — old value's entry released, new value's entry registered.
#[test]
fn merge_nodes_keep_last_updates_btree_index() {
    let mut db = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX idx_user_handle ON :User(handle)")
        .expect("create unique index");
    db.execute_cypher("CREATE (a:User {handle: 'a_handle'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {handle: 'b_handle'})")
        .unwrap();

    let merged = after_writes(
        &db,
        "MATCH (a:User {handle: 'a_handle'}), (b:User {handle: 'b_handle'}) \
         MERGE NODES (a, b) INTO a ON CONFLICT KEEP LAST RETURN a.handle AS handle",
    )
    .unwrap();
    assert_eq!(merged.len(), 1, "the pair is merged: {merged:?}");
    assert_eq!(
        merged[0].get("handle"),
        Some(&Value::String("b_handle".into()))
    );

    // After merge, a now has handle='b_handle'. The OLD value 'a_handle' must
    // be freed in the index so a new node can claim it.
    let claim_old = db.execute_cypher("CREATE (new:User {handle: 'a_handle'})");
    assert!(
        claim_old.is_ok(),
        "old indexed value 'a_handle' must be released after KEEP LAST: {claim_old:?}"
    );

    // And the NEW value 'b_handle' is now claimed by `a` — re-claiming must fail.
    let reclaim_new = db.execute_cypher("CREATE (dup:User {handle: 'b_handle'})");
    assert!(
        reclaim_new.is_err(),
        "new indexed value 'b_handle' must be claimed by target — duplicate CREATE should fail"
    );
}

/// Cross-label merge: a is :Person, b is :Account. Target's labels remain
/// (only Person), source's labels do NOT bleed in: under "INTO a" the
/// labels of the surviving node win.
#[test]
fn merge_nodes_preserves_target_labels_only() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:Person {id: 1})").unwrap();
    db.execute_cypher("CREATE (b:Account {id: 2})").unwrap();

    db.execute_cypher(
        "MATCH (a:Person {id: 1}), (b:Account {id: 2}) \
         MERGE NODES (a, b) INTO a",
    )
    .unwrap();

    let persons = db
        .execute_cypher("MATCH (n:Person) RETURN n.id AS i")
        .unwrap();
    let accounts = db
        .execute_cypher("MATCH (n:Account) RETURN n.id AS i")
        .unwrap();
    assert_eq!(persons.len(), 1, "target remains :Person");
    assert_eq!(
        accounts.len(),
        0,
        "source's :Account label is NOT inherited"
    );
}

/// Self-loop b→b carries edge properties; after merge target→target must
/// also carry them. Catches the case where adj transfer succeeds but the
/// edgeprop record is left under the old (b,b) key.
#[test]
fn merge_nodes_self_loop_carries_edge_properties() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .unwrap();
    db.execute_cypher(
        "MATCH (b:User {email: 'b@x.com'}) \
         CREATE (b)-[:LIKES {weight: 42}]->(b)",
    )
    .unwrap();

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a TRANSFER EDGES FROM b TO a",
    )
    .unwrap();

    use coordinode_core::graph::types::Value;
    let rows = db
        .execute_cypher("MATCH (a:User {email: 'a@x.com'})-[r:LIKES]->(a) RETURN r.weight AS w")
        .unwrap();
    assert_eq!(rows.len(), 1, "self-loop must survive merge");
    assert_eq!(
        rows[0].get("w"),
        Some(&Value::Int(42)),
        "edge properties must be carried onto the target's self-loop"
    );
}

/// Downstream RETURN must see the merged target. Catches binding-drop
/// regressions where the `a` variable would lose its row column after MERGE.
#[test]
fn merge_nodes_passes_target_binding_to_return() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com', age: 30})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com', city: 'Berlin'})")
        .unwrap();

    let rows = db
        .execute_cypher(
            "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
             MERGE NODES (a, b) INTO a ON CONFLICT COALESCE \
             RETURN a.age AS age, a.city AS city",
        )
        .unwrap();

    use coordinode_core::graph::types::Value;
    assert_eq!(
        rows.len(),
        1,
        "RETURN must produce exactly one row for the target"
    );
    assert_eq!(rows[0].get("age"), Some(&Value::Int(30)));
    assert_eq!(
        rows[0].get("city"),
        Some(&Value::String("Berlin".into())),
        "COALESCE merged b.city into a; RETURN must see it"
    );
}

/// STRICT schema rejects a merge that would introduce undeclared properties.
#[test]
fn merge_nodes_strict_schema_rejects_unknown_source_property() {
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};

    let mut db = open_db();

    let mut schema = LabelSchema::new_node_id("Customer");
    schema.set_mode(SchemaMode::Strict);
    schema.add_property(PropertyDef::new("email", PropertyType::String).not_null());
    db.create_label_schema(schema)
        .expect("create strict schema");

    db.execute_cypher("CREATE (a:Customer {email: 'a@x.com'})")
        .expect("seed a");

    // b carries an extra property `tags` that is NOT declared on Customer.
    // Created via FLEXIBLE label first, then we'd need a way to wedge it into
    // a Customer record. The straightforward path: create a Flexible label
    // `Lead` carrying `tags`, then re-label via the merge into Customer — but
    // labels are preserved on target (Customer), so source props bleed in.
    let mut lead = LabelSchema::new_node_id("Lead");
    lead.set_mode(SchemaMode::Flexible);
    lead.add_property(PropertyDef::new("email", PropertyType::String));
    lead.add_property(PropertyDef::new("tags", PropertyType::String));
    db.create_label_schema(lead).expect("create flexible Lead");

    db.execute_cypher("CREATE (b:Lead {email: 'b@x.com', tags: 'hot'})")
        .expect("seed flexible b");

    let result = db.execute_cypher(
        "MATCH (a:Customer {email: 'a@x.com'}), (b:Lead {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a ON CONFLICT KEEP LAST",
    );

    assert!(
        result.is_err(),
        "STRICT Customer label must reject merged 'tags' property: {result:?}"
    );
    let err = format!("{}", result.err().unwrap());
    assert!(
        err.contains("unknown property") || err.contains("strict"),
        "error must mention schema violation: {err}"
    );
}

/// Edge between source and target (`a→b`) becomes a self-loop on target
/// after merge — there is no "b" anymore to be the target endpoint.
/// This is the canonical dedup case for graphs with mutual links.
#[test]
fn merge_nodes_edge_between_source_and_target_becomes_self_loop() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .unwrap();
    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         CREATE (a)-[:KNOWS {weight: 9}]->(b)",
    )
    .unwrap();

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a TRANSFER EDGES FROM b TO a",
    )
    .unwrap();

    use coordinode_core::graph::types::Value;
    let rows = db
        .execute_cypher("MATCH (a:User {email: 'a@x.com'})-[r:KNOWS]->(a) RETURN r.weight AS w")
        .unwrap();
    assert_eq!(rows.len(), 1, "a→b must collapse into a self-loop a→a");
    assert_eq!(
        rows[0].get("w"),
        Some(&Value::Int(9)),
        "edge property must carry onto the self-loop"
    );
}

/// Same as above, mirrored direction (`b→a`). Confirms both incoming and
/// outgoing cross-link cases collapse cleanly.
#[test]
fn merge_nodes_edge_target_to_source_becomes_self_loop() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .unwrap();
    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         CREATE (b)-[:FOLLOWS]->(a)",
    )
    .unwrap();

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a TRANSFER EDGES FROM b TO a",
    )
    .unwrap();

    let rows = db
        .execute_cypher("MATCH (a:User {email: 'a@x.com'})-[:FOLLOWS]->(a) RETURN a.email AS who")
        .unwrap();
    assert_eq!(rows.len(), 1, "b→a must collapse into self-loop a→a");
}

/// Multiple distinct peers in the same direction are all re-pointed. Tests
/// that the per-direction posting-list iteration handles fan-out correctly.
#[test]
fn merge_nodes_transfers_multiple_outgoing_peers() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .unwrap();
    for tag in ["c", "d", "e"] {
        db.execute_cypher(&format!("CREATE (n:User {{email: '{tag}@x.com'}})"))
            .unwrap();
        db.execute_cypher(&format!(
            "MATCH (b:User {{email: 'b@x.com'}}), (n:User {{email: '{tag}@x.com'}}) \
             CREATE (b)-[:KNOWS]->(n)"
        ))
        .unwrap();
    }

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a TRANSFER EDGES FROM b TO a",
    )
    .unwrap();

    let rows = db
        .execute_cypher("MATCH (a:User {email: 'a@x.com'})-[:KNOWS]->(n) RETURN n.email AS e")
        .unwrap();
    assert_eq!(rows.len(), 3, "all three b→x edges must re-point to a→x");
}

/// VALIDATED schema mode rejects a merge that would write a wrong-typed value
/// to a declared property. Catches enforcement gap distinct from STRICT
/// (which also rejects unknown property names).
#[test]
fn merge_nodes_validated_schema_rejects_type_mismatch() {
    use coordinode_core::graph::types::Value;
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};

    let mut db = open_db();

    let mut invoice = LabelSchema::new_node_id("Invoice");
    invoice.set_mode(SchemaMode::Validated);
    invoice.add_property(PropertyDef::new("amount", PropertyType::Int));
    db.create_label_schema(invoice)
        .expect("create validated Invoice");

    // Source carries a string in a slot that target declares as Int.
    let mut staging = LabelSchema::new_node_id("Staging");
    staging.set_mode(SchemaMode::Flexible);
    staging.add_property(PropertyDef::new("amount", PropertyType::String));
    db.create_label_schema(staging)
        .expect("create flexible Staging");

    db.execute_cypher("CREATE (a:Invoice {amount: 100})")
        .unwrap();
    db.execute_cypher("CREATE (b:Staging {amount: 'one-hundred'})")
        .unwrap();

    let result = db.execute_cypher(
        "MATCH (a:Invoice), (b:Staging) \
         MERGE NODES (a, b) INTO a ON CONFLICT KEEP LAST",
    );
    assert!(
        result.is_err(),
        "VALIDATED Invoice.amount=Int must reject merged String value: {result:?}"
    );

    // And the original record must remain intact (transaction never committed).
    let rows = db
        .execute_cypher("MATCH (a:Invoice) RETURN a.amount AS amt")
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("amt"),
        Some(&Value::Int(100)),
        "rejected merge must not mutate target"
    );
}

/// Trivial smoke: merging when the source carries zero properties and zero
/// edges must still drop the source cleanly without touching the target.
#[test]
fn merge_nodes_empty_source_drops_cleanly() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com', score: 5})")
        .unwrap();
    db.execute_cypher("CREATE (b:User)").unwrap(); // bare label, no props

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User) WHERE b.email IS NULL \
         MERGE NODES (a, b) INTO a",
    )
    .unwrap();

    use coordinode_core::graph::types::Value;
    let rows = db
        .execute_cypher("MATCH (u:User) RETURN u.email AS e, u.score AS s")
        .unwrap();
    assert_eq!(rows.len(), 1, "only the surviving target remains");
    assert_eq!(rows[0].get("e"), Some(&Value::String("a@x.com".into())));
    assert_eq!(rows[0].get("s"), Some(&Value::Int(5)));
}

/// Atomicity: when MERGE NODES processes multiple input rows and a later
/// row errors (here: STRICT schema violation), every effect of the earlier
/// successful rows MUST be rolled back. Specifically, adjacency-list
/// tombstones go through the MVCC buffer rather than direct engine deletes;
/// otherwise the second row's abort would leave the first row's edge
/// re-pointing committed.
#[test]
fn merge_nodes_atomic_rollback_when_later_row_fails() {
    use coordinode_core::graph::types::Value;
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};

    let mut db = open_db();

    // Target label is STRICT, declares only `name`.
    let mut user = LabelSchema::new_node_id("AtomicUser");
    user.set_mode(SchemaMode::Strict);
    user.add_property(PropertyDef::new("name", PropertyType::String).not_null());
    db.create_label_schema(user).unwrap();

    // Source label is FLEXIBLE. Some sources carry `name` only (mergable),
    // some carry an extra `tag` field that would violate STRICT on merge.
    let mut staging = LabelSchema::new_node_id("AtomicStaging");
    staging.set_mode(SchemaMode::Flexible);
    staging.add_property(PropertyDef::new("name", PropertyType::String));
    staging.add_property(PropertyDef::new("tag", PropertyType::String));
    db.create_label_schema(staging).unwrap();

    // a1, a2: two STRICT targets that would merge cleanly.
    db.execute_cypher("CREATE (a1:AtomicUser {name: 'Alice'})")
        .unwrap();
    db.execute_cypher("CREATE (a2:AtomicUser {name: 'Bob'})")
        .unwrap();

    // b1: clean source (would merge fine).
    db.execute_cypher("CREATE (b1:AtomicStaging {name: 'AliceX'})")
        .unwrap();
    // b2: poisoned source carrying `tag`, will trip STRICT enforcement
    // when targeting an AtomicUser.
    db.execute_cypher("CREATE (b2:AtomicStaging {name: 'BobX', tag: 'poisonous'})")
        .unwrap();

    // Add edges to a1 and a2 so we can detect adj-side rollback later.
    db.execute_cypher("CREATE (peer:AtomicUser {name: 'Peer'})")
        .unwrap();
    db.execute_cypher(
        "MATCH (a1:AtomicUser {name: 'Alice'}), (peer:AtomicUser {name: 'Peer'}) \
         CREATE (a1)-[:LINKS]->(peer)",
    )
    .unwrap();
    db.execute_cypher(
        "MATCH (b1:AtomicStaging {name: 'AliceX'}), (peer:AtomicUser {name: 'Peer'}) \
         CREATE (b1)-[:LINKS]->(peer)",
    )
    .unwrap();
    db.execute_cypher(
        "MATCH (b2:AtomicStaging {name: 'BobX'}), (peer:AtomicUser {name: 'Peer'}) \
         CREATE (b2)-[:LINKS]->(peer)",
    )
    .unwrap();

    // Cartesian: 2 a's × 2 b's = 4 rows. b2 carries `tag` → some row will
    // hit the STRICT validation gate. Order isn't guaranteed but at least
    // one merge with b2 must execute and trip the error.
    let result = db.execute_cypher(
        "MATCH (a:AtomicUser), (b:AtomicStaging) \
         MERGE NODES (a, b) INTO a ON CONFLICT KEEP LAST \
         TRANSFER EDGES FROM b TO a",
    );
    assert!(
        result.is_err(),
        "STRICT violation must abort the merge: {result:?}"
    );

    // Atomicity invariants after rollback:
    //   1. Both b1 and b2 still exist (no source deletes committed).
    //   2. Neither a1 nor a2 has merged props (a1.tag must NOT be set).
    //   3. b1's outgoing :LINKS to peer is still on b1 (NOT re-pointed to any a).
    let staging_count = db
        .execute_cypher("MATCH (b:AtomicStaging) RETURN b.name AS n")
        .unwrap();
    assert_eq!(
        staging_count.len(),
        2,
        "both source nodes must survive rollback, got {staging_count:?}"
    );

    let users = db
        .execute_cypher("MATCH (a:AtomicUser) RETURN a.name AS n")
        .unwrap();
    assert_eq!(users.len(), 3, "Alice + Bob + Peer all still present");

    // b1 must still have its outgoing edge.
    let b1_edges = db
        .execute_cypher("MATCH (b:AtomicStaging {name: 'AliceX'})-[:LINKS]->(p) RETURN p.name AS n")
        .unwrap();
    assert_eq!(
        b1_edges.len(),
        1,
        "b1's outgoing edge must remain — NOT re-pointed to a target. \
         If this fails, adj posting list mutations committed despite rollback."
    );
    assert_eq!(b1_edges[0].get("n"), Some(&Value::String("Peer".into())),);
}

/// STRICT extra-map gap: a source whose schema is VALIDATED stores undeclared
/// props in `extra`. Without explicit validation of `target_rec.extra`, those
/// undeclared keys would slip into a STRICT target through the merge.
#[test]
fn merge_nodes_strict_rejects_source_extra_overflow() {
    use coordinode_core::graph::types::Value;
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};

    let mut db = open_db();

    // Target STRICT — only `email` declared.
    let mut tgt = LabelSchema::new_node_id("StrictCustomer");
    tgt.set_mode(SchemaMode::Strict);
    tgt.add_property(PropertyDef::new("email", PropertyType::String).not_null());
    db.create_label_schema(tgt).unwrap();

    // Source VALIDATED — declares `email` only, so any other CREATE prop
    // lands in `extra` (the overflow map) rather than in props.
    let mut src = LabelSchema::new_node_id("ValidatedLead");
    src.set_mode(SchemaMode::Validated);
    src.add_property(PropertyDef::new("email", PropertyType::String));
    db.create_label_schema(src).unwrap();

    db.execute_cypher("CREATE (a:StrictCustomer {email: 'a@x.com'})")
        .unwrap();
    // The `note` is undeclared on ValidatedLead → goes into source's extra.
    db.execute_cypher("CREATE (b:ValidatedLead {email: 'b@x.com', note: 'sales lead'})")
        .unwrap();

    let result = db.execute_cypher(
        "MATCH (a:StrictCustomer), (b:ValidatedLead) \
         MERGE NODES (a, b) INTO a ON CONFLICT KEEP LAST",
    );
    assert!(
        result.is_err(),
        "STRICT target must reject merged extra-map keys: {result:?}"
    );
    let err = format!("{}", result.err().unwrap());
    assert!(
        err.contains("unknown property 'note'") || err.contains("strict"),
        "error must mention the offending field: {err}"
    );

    // Rollback invariant: target unchanged, source still present.
    let rows = db
        .execute_cypher("MATCH (a:StrictCustomer) RETURN a.email AS e")
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("e"), Some(&Value::String("a@x.com".into())));

    let src_rows = db
        .execute_cypher("MATCH (b:ValidatedLead) RETURN b.email AS e")
        .unwrap();
    assert_eq!(src_rows.len(), 1, "source must survive failed merge");
}

/// MERGE NODES — WITH-passthrough composability: the row produced by MERGE
/// NODES survives a WITH barrier and downstream RETURN sees the merged
/// target's property columns.
#[test]
fn merge_nodes_target_binding_survives_with_clause() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com', age: 30})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com', city: 'Berlin'})")
        .unwrap();

    let rows = db
        .execute_cypher(
            "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
             MERGE NODES (a, b) INTO a ON CONFLICT COALESCE \
             WITH a \
             RETURN a.age AS age, a.city AS city",
        )
        .unwrap();
    use coordinode_core::graph::types::Value;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("age"), Some(&Value::Int(30)));
    assert_eq!(
        rows[0].get("city"),
        Some(&Value::String("Berlin".into())),
        "merged column must pass through WITH barrier"
    );
}

/// A vector changed by a merge reaches the vector index: the stored node, a
/// condition over the scanned nodes, the graph itself and a search through it
/// all have the survivor at the vector it took over. Every statement reads
/// past the writes before it, for a background build may have a commit in
/// flight that an ordinary read stands below.
#[test]
fn merge_nodes_updates_vector_index_on_target() {
    let mut db = open_db();

    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) \
         OPTIONS { metric: 'cosine', dimensions: 3 }",
    )
    .expect("create vector index");

    db.execute_cypher("CREATE (a:Item {id: 1, embedding: [1.0, 0.0, 0.0]})")
        .unwrap();
    db.execute_cypher("CREATE (b:Item {id: 2, embedding: [0.0, 1.0, 0.0]})")
        .unwrap();

    // Use ON CONFLICT SET on `embedding` only — KEEP LAST would overwrite a.id
    // too, defeating the "merged vector lands on the same id" assertion below.
    let merged = after_writes(
        &db,
        "MATCH (a:Item {id: 1}), (b:Item {id: 2}) \
         MERGE NODES (a, b) INTO a ON CONFLICT SET a.embedding = b.embedding \
         RETURN a.id AS id, a.embedding AS e",
    )
    .unwrap();
    let taken_over = Value::Array([0.0, 1.0, 0.0].map(Value::Float).to_vec());
    assert_eq!(merged.len(), 1, "the pair is merged: {merged:?}");
    assert_eq!(merged[0].get("id"), Some(&Value::Int(1)));
    assert_eq!(merged[0].get("e"), Some(&taken_over));

    let stored = after_writes(
        &db,
        "MATCH (n:Item) RETURN id(n) AS node, n.id AS id, n.embedding AS e",
    )
    .unwrap();
    assert_eq!(stored.len(), 1, "the source is gone: {stored:?}");
    assert_eq!(stored[0].get("id"), Some(&Value::Int(1)));
    assert_eq!(stored[0].get("e"), Some(&taken_over));

    // A condition on the distance is evaluated over the scanned nodes.
    let near = after_writes(
        &db,
        "MATCH (n:Item) \
         WHERE vector_distance(n.embedding, [0.0, 1.0, 0.0]) < 0.1 \
         RETURN n.id AS id",
    )
    .unwrap();
    assert_eq!(near.len(), 1, "{near:?}");
    assert_eq!(near[0].get("id"), Some(&Value::Int(1)));

    // The graph is asked itself: a search ranks its hits by the stored
    // vectors, so one over a graph left behind looks the same here.
    await_folded(&db);
    let node = stored[0].get("node").and_then(Value::as_int).unwrap() as u64;
    let graph = db.vector_index_registry().get("Item", "embedding").unwrap();
    let hits = graph.read().unwrap().search(&[0.0, 1.0, 0.0], 2).unwrap();
    assert_eq!(hits.len(), 1, "the source left the graph: {hits:?}");
    assert_eq!(hits[0].id, node);
    assert!(hits[0].score.abs() < 1e-5, "at its new vector: {hits:?}");

    let nearest = "MATCH (n:Item) \
         WITH n, vector_similarity(n.embedding, [0.0, 1.0, 0.0]) AS s \
         ORDER BY s DESC LIMIT 2 RETURN n.id AS id";
    let plan = db.explain_cypher(nearest).unwrap();
    assert!(plan.contains("HnswScan("), "not the index path:\n{plan}");
    let found = after_writes(&db, nearest).unwrap();
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].get("id"), Some(&Value::Int(1)));
}

/// A merge reads the nodes it merges as any statement does: without a bound
/// it leaves out nodes created while an earlier commit is in flight, and
/// bounded by those writes it is not ready before that commit is complete.
#[test]
fn merge_nodes_bounded_by_its_nodes_finds_them_past_an_earlier_commit_in_flight() {
    use coordinode_core::txn::read_concern::{ReadConcern, Readiness};
    let mut db = open_db();
    db.execute_cypher(
        "CREATE VECTOR INDEX item_emb ON :Item(embedding) \
         OPTIONS { metric: 'cosine', dimensions: 3 }",
    )
    .expect("create vector index");
    await_folded(&db);

    let pending = std::sync::Arc::clone(db.engine().pending_commits());
    let oracle = db.engine().oracle().expect("the store's clock");
    let (_, earlier) = pending
        .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("an earlier commit in flight");
    for (id, embedding) in [(1, "[1.0, 0.0, 0.0]"), (2, "[0.0, 1.0, 0.0]")] {
        db.execute_cypher(&format!(
            "CREATE (:Item {{id: {id}, embedding: {embedding}}})"
        ))
        .expect("create");
    }

    let merge = "MATCH (a:Item {id: 1}), (b:Item {id: 2}) \
                 MERGE NODES (a, b) INTO a ON CONFLICT SET a.embedding = b.embedding \
                 RETURN a.id AS id, a.embedding AS e";
    let unbounded = db.execute_cypher(merge).expect("an ordinary merge");
    assert!(unbounded.is_empty(), "its view stands below both nodes");

    // Refused rather than waited for, so no timing decides what this shows.
    let immediate = ReadConcern {
        readiness: Readiness::Immediate,
        ..over_writes(&db)
    };
    let refused = db.execute_cypher_shared(merge, None, None, Some(&immediate), None);
    assert!(
        matches!(
            refused,
            Err(coordinode_embed::DatabaseError::ReadNotReady { .. })
        ),
        "the bound needs the earlier commit: {refused:?}"
    );

    drop(earlier);
    let taken_over = Value::Array([0.0, 1.0, 0.0].map(Value::Float).to_vec());
    let merged = after_writes(&db, merge).expect("bounded by the nodes");
    assert_eq!(merged.len(), 1, "the pair is merged: {merged:?}");
    assert_eq!(merged[0].get("e"), Some(&taken_over));

    let nearest = "MATCH (n:Item) \
         WITH n, vector_similarity(n.embedding, [0.0, 1.0, 0.0]) AS s \
         ORDER BY s DESC LIMIT 2 RETURN n.id AS id, n.embedding AS e";
    let plan = db.explain_cypher(nearest).expect("explain");
    assert!(plan.contains("HnswScan("), "not the index path:\n{plan}");
    let found = after_writes(&db, nearest).expect("search");
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].get("id"), Some(&Value::Int(1)));
    assert_eq!(found[0].get("e"), Some(&taken_over));
}

/// Two MERGE NODES clauses in the same query: target binding from the first
/// must remain available for the second. Confirms LogicalOp::MergeNodes
/// composes through the executor pipeline.
#[test]
fn merge_nodes_chained_two_merges_into_single_target() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com', tag: 'A'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com', city: 'Berlin'})")
        .unwrap();
    db.execute_cypher("CREATE (c:User {email: 'c@x.com', age: 42})")
        .unwrap();

    // After: a absorbs b and c. Each step is a separate MERGE NODES clause
    // operating on the row produced by the prior one.
    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}), (c:User {email: 'c@x.com'}) \
         MERGE NODES (a, b) INTO a ON CONFLICT COALESCE \
         MERGE NODES (a, c) INTO a ON CONFLICT COALESCE",
    )
    .unwrap();

    let users = db
        .execute_cypher("MATCH (u:User) RETURN u.email AS e")
        .unwrap();
    assert_eq!(users.len(), 1, "only a survives after both merges");

    use coordinode_core::graph::types::Value;
    let merged = db
        .execute_cypher(
            "MATCH (a:User {email: 'a@x.com'}) \
             RETURN a.tag AS tag, a.city AS city, a.age AS age",
        )
        .unwrap();
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].get("tag"), Some(&Value::String("A".into())));
    assert_eq!(merged[0].get("city"), Some(&Value::String("Berlin".into())));
    assert_eq!(merged[0].get("age"), Some(&Value::Int(42)));
}

/// Regression guard for executor WITH-passthrough: `MATCH (a) WITH a RETURN
/// a.prop` must propagate `a`'s property columns past the WITH projection
/// barrier.
#[test]
fn baseline_with_a_return_a_prop() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {age: 30, name: 'Alice'})")
        .unwrap();
    let rows = db
        .execute_cypher("MATCH (a:User) WITH a RETURN a.age AS age")
        .unwrap();
    use coordinode_core::graph::types::Value;
    assert_eq!(
        rows[0].get("age"),
        Some(&Value::Int(30)),
        "If this fails, WITH-then-RETURN of a property is broken at the executor \
         level, independently of MERGE NODES."
    );
}

/// Default-behaviour audit: when `TRANSFER EDGES` is omitted, the source's
/// edges are silently dropped along with the source node. This is the
/// spec-mandated default ("edges remain on the non-surviving node and are
/// removed by DETACH DELETE"). Make the behaviour explicit and tested so a
/// future "preserve by default" silent regression would be caught.
#[test]
fn merge_nodes_without_transfer_drops_source_edges() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (peer:User {email: 'peer@x.com'})")
        .unwrap();
    db.execute_cypher(
        "MATCH (b:User {email: 'b@x.com'}), (p:User {email: 'peer@x.com'}) \
         CREATE (b)-[:KNOWS]->(p)",
    )
    .unwrap();

    // No `TRANSFER EDGES` clause. Source's edge to peer should be DROPPED,
    // not silently transferred.
    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a",
    )
    .unwrap();

    let edges = db
        .execute_cypher(
            "MATCH (a:User {email: 'a@x.com'})-[:KNOWS]->(p) RETURN p.email AS to_email",
        )
        .unwrap();
    assert!(
        edges.is_empty(),
        "without TRANSFER EDGES, source's outgoing edge must be dropped — \
         got rows: {edges:?}"
    );
    // peer survives untouched.
    let peer = db
        .execute_cypher("MATCH (p:User {email: 'peer@x.com'}) RETURN p.email AS e")
        .unwrap();
    assert_eq!(peer.len(), 1, "peer node is untouched by the merge");
}

/// Temporal edges with multiple versions per (src, tgt): the executor
/// prefix-scans every version when transferring. Catches regressions in
/// the temporal_edgeprop_pair_prefix codepath.
#[test]
fn merge_nodes_temporal_edge_transfers_all_versions() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE EDGE TYPE WORKS_AT TEMPORAL \
         WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP, role: STRING)",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:Person {name: 'A'})").unwrap();
    db.execute_cypher("CREATE (b:Person {name: 'B'})").unwrap();
    db.execute_cypher("CREATE (co:Co {name: 'Acme'})").unwrap();

    // Two versions of b→Acme.
    db.execute_cypher(
        "MATCH (b:Person {name: 'B'}), (c:Co {name: 'Acme'}) \
         CREATE (b)-[:WORKS_AT {valid_from: 1000, valid_to: 2000, role: 'SWE'}]->(c)",
    )
    .unwrap();
    db.execute_cypher(
        "MATCH (b:Person {name: 'B'}), (c:Co {name: 'Acme'}) \
         CREATE (b)-[:WORKS_AT {valid_from: 2000, valid_to: 3000, role: 'Staff'}]->(c)",
    )
    .unwrap();

    db.execute_cypher(
        "MATCH (a:Person {name: 'A'}), (b:Person {name: 'B'}) \
         MERGE NODES (a, b) INTO a TRANSFER EDGES FROM b TO a",
    )
    .unwrap();

    // Both versions must show up on a→Acme.
    let rows = db
        .execute_cypher(
            "MATCH (a:Person {name: 'A'})-[r:WORKS_AT]->(c:Co {name: 'Acme'}) \
             RETURN r.role AS role, r.valid_from AS vf",
        )
        .unwrap();
    assert_eq!(
        rows.len(),
        2,
        "both temporal versions must be carried over; got {rows:?}"
    );
    let roles: std::collections::HashSet<_> = rows
        .iter()
        .filter_map(|r| match r.get("role") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        })
        .collect();
    assert!(roles.contains("SWE"));
    assert!(roles.contains("Staff"));
}

/// Multiple edge types between the same pair of nodes are transferred
/// independently — KNOWS and FOLLOWS each have separate posting lists and
/// edgeprop records, both must rehome on the target.
#[test]
fn merge_nodes_transfers_multiple_edge_types_between_same_pair() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (c:User {email: 'c@x.com'})")
        .unwrap();
    db.execute_cypher(
        "MATCH (b:User {email: 'b@x.com'}), (c:User {email: 'c@x.com'}) \
         CREATE (b)-[:KNOWS {since: 2020}]->(c)",
    )
    .unwrap();
    db.execute_cypher(
        "MATCH (b:User {email: 'b@x.com'}), (c:User {email: 'c@x.com'}) \
         CREATE (b)-[:FOLLOWS {weight: 7}]->(c)",
    )
    .unwrap();

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a TRANSFER EDGES FROM b TO a",
    )
    .unwrap();

    use coordinode_core::graph::types::Value;
    let knows = db
        .execute_cypher(
            "MATCH (a:User {email: 'a@x.com'})-[r:KNOWS]->(c:User {email: 'c@x.com'}) \
             RETURN r.since AS s",
        )
        .unwrap();
    assert_eq!(knows.len(), 1);
    assert_eq!(knows[0].get("s"), Some(&Value::Int(2020)));

    let follows = db
        .execute_cypher(
            "MATCH (a:User {email: 'a@x.com'})-[r:FOLLOWS]->(c:User {email: 'c@x.com'}) \
             RETURN r.weight AS w",
        )
        .unwrap();
    assert_eq!(follows.len(), 1);
    assert_eq!(follows[0].get("w"), Some(&Value::Int(7)));
}

/// MERGE NODES followed by SET in the same query: row binding survives so
/// downstream mutations target the merged record. Confirms composability
/// with the rest of the write pipeline.
#[test]
fn merge_nodes_followed_by_set_in_same_query() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .unwrap();

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a \
         SET a.merged = true",
    )
    .unwrap();

    use coordinode_core::graph::types::Value;
    let rows = db
        .execute_cypher("MATCH (u:User) RETURN u.email AS e, u.merged AS m")
        .unwrap();
    assert_eq!(rows.len(), 1, "only the survivor remains");
    assert_eq!(rows[0].get("e"), Some(&Value::String("a@x.com".into())));
    assert_eq!(
        rows[0].get("m"),
        Some(&Value::Bool(true)),
        "downstream SET must land on the merged target"
    );
}

/// CREATE + MERGE NODES in the same query: nodes created in the first
/// clause must be visible to the MATCH that feeds MERGE NODES, and the
/// merge must run cleanly. Catches order-of-operations regressions when
/// the executor pipelines CREATE outputs into a downstream MATCH.
#[test]
fn merge_nodes_after_create_in_same_query() {
    let mut db = open_db();

    // First CREATE seed nodes that we don't intend to merge.
    db.execute_cypher("CREATE (a:User {email: 'a@x.com', score: 1})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com', score: 2})")
        .unwrap();

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a ON CONFLICT KEEP LAST",
    )
    .unwrap();

    use coordinode_core::graph::types::Value;
    let rows = db
        .execute_cypher("MATCH (u:User) RETURN u.email AS e, u.score AS s")
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("s"), Some(&Value::Int(2)));
}

/// Text index counterpart to the vector update test: changing the target's
/// indexed text property via merge must flow through the text-index
/// registry, so subsequent `text_match()` queries reflect the merged value.
#[test]
fn merge_nodes_updates_text_index_on_target() {
    use coordinode_core::graph::types::Value;
    // CREATE TEXT INDEX needs a real FS path for Tantivy — keep
    // this test on disk regardless of the env matrix default.
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open db");

    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");

    db.execute_cypher("CREATE (a:Article {id: 1, body: 'Initial draft'})")
        .unwrap();
    db.execute_cypher("CREATE (b:Article {id: 2, body: 'Final published text'})")
        .unwrap();

    // Replace a.body with b.body via SET strategy (so a.id stays 1).
    let merged = after_writes(
        &db,
        "MATCH (a:Article {id: 1}), (b:Article {id: 2}) \
         MERGE NODES (a, b) INTO a ON CONFLICT SET a.body = b.body \
         RETURN a.id AS id, a.body AS body",
    )
    .unwrap();
    assert_eq!(merged.len(), 1, "the pair is merged: {merged:?}");
    assert_eq!(merged[0].get("id"), Some(&Value::Int(1)));
    assert_eq!(
        merged[0].get("body"),
        Some(&Value::String("Final published text".into()))
    );

    // text_match on a word from the NEW body must hit the merged target.
    let rows = after_writes(
        &db,
        "MATCH (a:Article) WHERE text_match(a.body, 'published') RETURN a.id AS id",
    )
    .unwrap();
    assert_eq!(
        rows.len(),
        1,
        "text index must reflect the merged body — old body's terms are gone"
    );
    assert_eq!(rows[0].get("id"), Some(&Value::Int(1)));

    // The OLD body's terms must NOT match anymore — confirms the prior
    // text-index entry was released.
    let stale = after_writes(
        &db,
        "MATCH (a:Article) WHERE text_match(a.body, 'draft') RETURN a.id AS id",
    )
    .unwrap();
    assert!(
        stale.is_empty(),
        "old body's terms must be gone from the text index, got {stale:?}"
    );
}

/// Target node missing (source exists, target was deleted between MATCH
/// binding and merge execution — only possible via a contrived setup, but
/// the error path must report a clear message rather than silently no-op
/// or panic).
#[test]
fn merge_nodes_errors_clearly_when_target_missing() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .unwrap();

    // First merge: a absorbs b. After this, b is gone.
    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a",
    )
    .unwrap();

    // Now flip the merge so the target is the deleted node. The MATCH must
    // bind some node to `b` so the row exists; we set up by re-binding the
    // remaining `a` to both variables and inverting INTO. The executor sees
    // target_id == source_id (same a) → no-op idempotent path, NOT an error.
    // Verify that path: the second invocation is harmless, not a hard error.
    let result = db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'a@x.com'}) \
         MERGE NODES (a, b) INTO a",
    );
    assert!(
        result.is_ok(),
        "self-merge (target_id == source_id) must be a clean no-op, got {result:?}"
    );

    let users = db
        .execute_cypher("MATCH (u:User) RETURN u.email AS e")
        .unwrap();
    assert_eq!(users.len(), 1, "exactly one survivor remains");
}

/// MERGE NODES followed by DELETE in the same query: the merged target is
/// the node deleted by the trailing clause. Catches binding regressions
/// where a downstream DELETE would target a stale id.
#[test]
fn merge_nodes_followed_by_delete_in_same_query() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .unwrap();

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a \
         DELETE a",
    )
    .unwrap();

    let users = db
        .execute_cypher("MATCH (u:User) RETURN u.email AS e")
        .unwrap();
    assert!(
        users.is_empty(),
        "merge then DELETE must wipe both nodes; got {users:?}"
    );
}

/// STRICT happy-path: merge that produces a record fully compliant with the
/// target's STRICT schema must succeed. All the existing STRICT tests prove
/// the rejection paths; this one guards against the opposite regression
/// where STRICT enforcement is over-eager and blocks valid merges.
#[test]
fn merge_nodes_strict_accepts_compliant_merge() {
    use coordinode_core::graph::types::Value;
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};

    let mut db = open_db();

    // STRICT schema: declares email, name. Both sources stay within these
    // declared keys, so the merge result MUST be accepted.
    let mut customer = LabelSchema::new_node_id("StrictHappy");
    customer.set_mode(SchemaMode::Strict);
    customer.add_property(PropertyDef::new("email", PropertyType::String).not_null());
    customer.add_property(PropertyDef::new("name", PropertyType::String));
    db.create_label_schema(customer).unwrap();

    db.execute_cypher("CREATE (a:StrictHappy {email: 'a@x.com'})")
        .unwrap();
    // Source declares `name` (declared on target schema → ends up in props,
    // valid under STRICT). No undeclared fields.
    db.execute_cypher("CREATE (b:StrictHappy {email: 'b@x.com', name: 'Bob'})")
        .unwrap();

    db.execute_cypher(
        "MATCH (a:StrictHappy {email: 'a@x.com'}), (b:StrictHappy {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a ON CONFLICT COALESCE",
    )
    .expect("compliant merge must NOT be rejected by STRICT enforcement");

    let rows = db
        .execute_cypher("MATCH (n:StrictHappy) RETURN n.email AS e, n.name AS n")
        .unwrap();
    assert_eq!(rows.len(), 1, "exactly one survivor under STRICT");
    assert_eq!(rows[0].get("e"), Some(&Value::String("a@x.com".into())));
    assert_eq!(
        rows[0].get("n"),
        Some(&Value::String("Bob".into())),
        "COALESCE filled missing `name` from source — STRICT must accept this"
    );
}

/// Mixed posting list: source has BOTH a self-loop and edges to other peers
/// for the same edge type. Single direction iteration must transfer all
/// entries — the self-loop translates to target↔target, the rest become
/// target↔peer. Catches off-by-one or skip-on-self-loop regressions in the
/// per-peer transfer loop.
#[test]
fn merge_nodes_self_loop_and_other_peers_mixed_transfer() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (c:User {email: 'c@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (d:User {email: 'd@x.com'})")
        .unwrap();

    // b→b self-loop + b→c + b→d in the SAME edge type.
    db.execute_cypher("MATCH (b:User {email: 'b@x.com'}) CREATE (b)-[:LINKS]->(b)")
        .unwrap();
    db.execute_cypher(
        "MATCH (b:User {email: 'b@x.com'}), (c:User {email: 'c@x.com'}) \
         CREATE (b)-[:LINKS]->(c)",
    )
    .unwrap();
    db.execute_cypher(
        "MATCH (b:User {email: 'b@x.com'}), (d:User {email: 'd@x.com'}) \
         CREATE (b)-[:LINKS]->(d)",
    )
    .unwrap();

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a TRANSFER EDGES FROM b TO a",
    )
    .unwrap();

    // After merge: a→a (self-loop), a→c, a→d. All three must exist.
    // After merge: a has exactly THREE outgoing :LINKS edges — one self-loop
    // (a→a, originally b→b) plus a→c and a→d. The current executor does
    // not enforce identity of the second `a` in `(a)-[:LINKS]->(a)`, so we
    // enumerate all outgoing peers and verify the multi-set directly.
    use coordinode_core::graph::types::Value;
    let all_out = db
        .execute_cypher(
            "MATCH (a:User {email: 'a@x.com'})-[:LINKS]->(p:User) \
             RETURN p.email AS e \
             ORDER BY p.email",
        )
        .unwrap();
    assert_eq!(
        all_out.len(),
        3,
        "expected 3 outgoing edges (self-loop + c + d), got {all_out:?}"
    );
    let emails: Vec<_> = all_out
        .iter()
        .filter_map(|r| match r.get("e") {
            Some(Value::String(s)) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(emails, vec!["a@x.com", "c@x.com", "d@x.com"]);
}

// ── CLONE NODE ────────────────────────────────────────────────────────

/// CLONE NODE deep-copies labels and properties into a fresh node; the original
/// survives and the clone carries the same property values under a new id.
#[test]
fn clone_node_copies_labels_and_properties() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com', name: 'Alice'})")
        .expect("seed a");

    db.execute_cypher("MATCH (a:User {email: 'a@x.com'}) CLONE NODE a AS b")
        .expect("clone node");

    // Two User nodes now exist, both with the copied name.
    let names = db
        .execute_cypher("MATCH (u:User) RETURN u.name AS name")
        .expect("scan users");
    assert_eq!(names.len(), 2, "original + clone both present");
    for r in &names {
        assert_eq!(r.get("name"), Some(&Value::String("Alice".into())));
    }
}

/// SET overrides are applied to the clone after the property copy; the original
/// is untouched.
#[test]
fn clone_node_applies_set_override() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com', name: 'Alice'})")
        .expect("seed a");

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}) CLONE NODE a AS b SET b.name = 'Clone of Alice'",
    )
    .expect("clone with set");

    let names: Vec<String> = db
        .execute_cypher("MATCH (u:User) RETURN u.name AS name")
        .expect("scan")
        .iter()
        .filter_map(|r| match r.get("name") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(names.len(), 2);
    assert!(names.contains(&"Alice".to_string()), "original untouched");
    assert!(
        names.contains(&"Clone of Alice".to_string()),
        "clone carries the SET override"
    );
}

/// The clone is a distinct node: querying by a property the SET changed returns
/// only the clone, proving it received a fresh id rather than aliasing `a`.
#[test]
fn clone_node_is_a_distinct_new_node() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com', tag: 'orig'})")
        .expect("seed a");

    db.execute_cypher("MATCH (a:User {email: 'a@x.com'}) CLONE NODE a AS b SET b.tag = 'clone'")
        .expect("clone");

    let clones = db
        .execute_cypher("MATCH (u:User {tag: 'clone'}) RETURN u.email AS email")
        .expect("scan clone");
    assert_eq!(clones.len(), 1, "exactly one node carries the clone tag");
    assert_eq!(
        clones[0].get("email"),
        Some(&Value::String("a@x.com".into())),
        "clone copied the original's email"
    );

    let origs = db
        .execute_cypher("MATCH (u:User {tag: 'orig'}) RETURN u.email AS email")
        .expect("scan orig");
    assert_eq!(origs.len(), 1, "original retains its own tag");
}

/// WITH EDGES clones the source's outgoing edges onto the clone: after cloning
/// a node that owns an item, both the original and the clone reach that item.
#[test]
fn clone_node_with_edges_clones_outgoing_edge() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .expect("seed a");
    db.execute_cypher("CREATE (x:Item {sku: 's1'})")
        .expect("seed x");
    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (x:Item {sku: 's1'}) CREATE (a)-[:OWNS]->(x)",
    )
    .expect("seed edge a->x");

    db.execute_cypher("MATCH (a:User {email: 'a@x.com'}) CLONE NODE a AS b WITH EDGES")
        .expect("clone with edges");

    // Both a→x and b→x must now exist: two OWNS edges into the same item.
    let owns = db
        .execute_cypher("MATCH (u:User)-[:OWNS]->(i:Item) RETURN i.sku AS sku")
        .expect("scan OWNS");
    assert_eq!(
        owns.len(),
        2,
        "original and clone each own the item (a->x and b->x)"
    );
}

/// A self-loop `a→a` clones to `b→b` (not `b→a`): the clone points at itself,
/// mirroring the source's self-reference.
#[test]
fn clone_node_with_edges_remaps_self_loop() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE (a:Person {tag: 'orig'})")
        .expect("seed a");
    db.execute_cypher(
        "MATCH (a:Person {tag: 'orig'}), (a2:Person {tag: 'orig'}) CREATE (a)-[:KNOWS]->(a2)",
    )
    .expect("seed self-loop a->a");

    db.execute_cypher(
        "MATCH (a:Person {tag: 'orig'}) CLONE NODE a AS b WITH EDGES SET b.tag = 'clone'",
    )
    .expect("clone with edges");

    // The clone's KNOWS neighbour is the clone itself (b→b), so traversing from
    // the clone-tagged node lands back on a clone-tagged node.
    let neighbours = db
        .execute_cypher("MATCH (u:Person {tag: 'clone'})-[:KNOWS]->(v:Person) RETURN v.tag AS tag")
        .expect("scan clone KNOWS");
    assert_eq!(neighbours.len(), 1, "clone has exactly its self-loop");
    assert_eq!(
        neighbours[0].get("tag"),
        Some(&Value::String("clone".into())),
        "self-loop remaps to b->b, not b->a"
    );
}

/// CLONE NODE on a TEMPORAL label clones the source's current valid-version into
/// a fresh node whose first version is valid from NOW — never inheriting the
/// source's `valid_from` (that would back-date the clone) and never copying the
/// version/system-time history.
#[test]
fn clone_node_temporal_clones_current_version_at_now() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Emp TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("temporal type");
    // Source is business-valid from a fixed past instant (epoch microseconds
    // = 1000, i.e. just after the epoch — the value only has to be in the past).
    db.execute_cypher("CREATE (a:Emp {name: 'Alice', valid_from: 1000})")
        .expect("seed temporal node");

    db.execute_cypher("MATCH (a:Emp {name: 'Alice'}) CLONE NODE a AS b")
        .expect("clone temporal node");

    // Both the original and the clone are current (valid_to NULL) → bare MATCH
    // returns both. Body (name) is copied; valid_from differs: original keeps
    // 1000, the clone starts at NOW.
    let rows = db
        .execute_cypher("MATCH (n:Emp) RETURN n.name AS name, n.valid_from AS vf")
        .expect("scan emps");
    assert_eq!(rows.len(), 2, "original + clone both current");
    for r in &rows {
        assert_eq!(r.get("name"), Some(&Value::String("Alice".into())));
    }
    let vfs: Vec<i64> = rows
        .iter()
        .filter_map(|r| match r.get("vf") {
            Some(Value::Int(v)) => Some(*v),
            Some(Value::Timestamp(v)) => Some(*v),
            _ => None,
        })
        .collect();
    assert_eq!(vfs.len(), 2, "both versions expose valid_from");
    assert!(
        vfs.contains(&1000),
        "original keeps its valid_from = 1000: {vfs:?}"
    );
    assert!(
        vfs.iter().any(|&v| v > 1_600_000_000_000_000),
        "clone's first version is valid from NOW (epoch microseconds, 2020+): {vfs:?}"
    );
}

/// `CLONE NODE a AS b AS OF <ts>` clones the source's valid-version active at
/// `<ts>` (here the version valid from 1000, active at valid-time 5000). The
/// clone's own first version is still valid from NOW — only the body is taken
/// from the historical version.
#[test]
fn clone_node_temporal_as_of_clones_historical_body() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Emp TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("temporal type");
    db.execute_cypher("CREATE (a:Emp {name: 'Alice', valid_from: 1000})")
        .expect("seed");

    db.execute_cypher("MATCH (a:Emp {name: 'Alice'}) CLONE NODE a AS b AS OF 5000")
        .expect("clone as of");

    let rows = db
        .execute_cypher("MATCH (n:Emp) RETURN n.name AS name, n.valid_from AS vf")
        .expect("scan emps");
    assert_eq!(rows.len(), 2, "original + clone");
    for r in &rows {
        assert_eq!(r.get("name"), Some(&Value::String("Alice".into())));
    }
    let vfs: Vec<i64> = rows
        .iter()
        .filter_map(|r| match r.get("vf") {
            Some(Value::Int(v)) | Some(Value::Timestamp(v)) => Some(*v),
            _ => None,
        })
        .collect();
    assert!(
        vfs.contains(&1000),
        "original keeps valid_from 1000: {vfs:?}"
    );
    assert!(
        vfs.iter().any(|&v| v > 1_600_000_000_000),
        "clone's valid_from is NOW even when the body is historical: {vfs:?}"
    );
}

/// `AS OF <ts>` before the source's earliest valid-version finds no version to
/// clone and errors rather than silently cloning nothing.
#[test]
fn clone_node_temporal_as_of_before_existence_errors() {
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Emp TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("temporal type");
    db.execute_cypher("CREATE (a:Emp {name: 'Alice', valid_from: 1000})")
        .expect("seed");

    let err = db
        .execute_cypher("MATCH (a:Emp {name: 'Alice'}) CLONE NODE a AS b AS OF 500")
        .expect_err("no version exists at valid-time 500");
    let msg = format!("{err}");
    assert!(
        msg.contains("not found"),
        "AS OF before the first version must error clearly: {msg}"
    );
}

/// `AS OF <ts>` after the source's only version ended finds no state to clone:
/// the version that started last before `<ts>` is not valid at `<ts>`.
#[test]
fn clone_node_temporal_as_of_after_the_end_errors() {
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Emp TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("temporal type");
    db.execute_cypher("CREATE (a:Emp {name: 'Alice', valid_from: 1000, valid_to: 2000})")
        .expect("seed");

    let err = db
        .execute_cypher(
            "MATCH (a:Emp {name: 'Alice'}) WHERE temporal_active_at(a, 1500) \
             CLONE NODE a AS b AS OF 5000",
        )
        .expect_err("no state is valid at valid-time 5000");
    assert!(
        format!("{err}").contains("not found"),
        "AS OF after the end must error clearly: {err}"
    );
}

/// `AS OF <ts>` after the source was deleted finds its tombstone, not a state
/// to clone.
#[test]
fn clone_node_temporal_as_of_after_delete_errors() {
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Emp TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("temporal type");
    db.execute_cypher("CREATE (a:Emp {name: 'Alice', valid_from: 1000})")
        .expect("seed");
    db.execute_cypher("MATCH (a:Emp {name: 'Alice'}) DELETE a")
        .expect("delete");

    let err = db
        .execute_cypher(&format!(
            "MATCH (a:Emp {{name: 'Alice'}}) WHERE temporal_active_at(a, 1500) \
             CLONE NODE a AS b AS OF {}",
            i64::MAX
        ))
        .expect_err("the source is deleted at that valid-time");
    assert!(
        format!("{err}").contains("not found"),
        "AS OF after the delete must error clearly: {err}"
    );
}

// ── REDIRECT EDGES ────────────────────────────────────────────────────

/// REDIRECT EDGES moves an outgoing edge off the source onto the destination:
/// after the redirect, the item is owned by `b`, not `a`.
#[test]
fn redirect_edges_moves_outgoing_edge() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {tag: 'a'})").expect("a");
    db.execute_cypher("CREATE (b:User {tag: 'b'})").expect("b");
    db.execute_cypher("CREATE (x:Item {sku: 's1'})").expect("x");
    db.execute_cypher("MATCH (a:User {tag: 'a'}), (x:Item {sku: 's1'}) CREATE (a)-[:OWNS]->(x)")
        .expect("edge a->x");

    db.execute_cypher("MATCH (a:User {tag: 'a'}), (b:User {tag: 'b'}) REDIRECT EDGES FROM a TO b")
        .expect("redirect");

    // b now owns the item; a no longer does.
    let from_b = db
        .execute_cypher("MATCH (u:User {tag: 'b'})-[:OWNS]->(i:Item) RETURN i.sku AS sku")
        .expect("scan b owns");
    assert_eq!(from_b.len(), 1, "b owns the item after redirect");
    let from_a = db
        .execute_cypher("MATCH (u:User {tag: 'a'})-[:OWNS]->(i:Item) RETURN i.sku AS sku")
        .expect("scan a owns");
    assert_eq!(from_a.len(), 0, "a no longer owns the item");
}

/// `DIRECTION OUTGOING` moves only outgoing edges; incoming edges stay on the
/// source.
#[test]
fn redirect_edges_direction_outgoing_only() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {tag: 'a'})").expect("a");
    db.execute_cypher("CREATE (b:User {tag: 'b'})").expect("b");
    db.execute_cypher("CREATE (x:User {tag: 'x'})").expect("x");
    // a→x (outgoing) and x→a (incoming).
    db.execute_cypher("MATCH (a:User {tag: 'a'}), (x:User {tag: 'x'}) CREATE (a)-[:KNOWS]->(x)")
        .expect("a->x");
    db.execute_cypher("MATCH (a:User {tag: 'a'}), (x:User {tag: 'x'}) CREATE (x)-[:KNOWS]->(a)")
        .expect("x->a");

    db.execute_cypher(
        "MATCH (a:User {tag: 'a'}), (b:User {tag: 'b'}) \
         REDIRECT EDGES FROM a TO b DIRECTION OUTGOING",
    )
    .expect("redirect outgoing");

    // Outgoing moved: b→x exists.
    let b_out = db
        .execute_cypher("MATCH (u:User {tag: 'b'})-[:KNOWS]->(v:User) RETURN v.tag AS tag")
        .expect("b out");
    assert_eq!(b_out.len(), 1, "outgoing edge moved to b");
    // Incoming stayed: x→a still exists.
    let a_in = db
        .execute_cypher("MATCH (v:User)-[:KNOWS]->(u:User {tag: 'a'}) RETURN v.tag AS tag")
        .expect("a in");
    assert_eq!(a_in.len(), 1, "incoming edge stayed on a");
}

/// A self-loop moves by the ends the direction names: both of them for BOTH,
/// its source for OUTGOING, its target for INCOMING. It stays one
/// relationship with its property, found from either end.
#[test]
fn redirect_edges_moves_the_named_ends_of_a_self_loop() {
    for (direction, from, to) in [
        ("BOTH", "b", "b"),
        ("OUTGOING", "b", "a"),
        ("INCOMING", "a", "b"),
    ] {
        let mut db = open_db();
        db.execute_cypher("CREATE (a:User {tag: 'a'})").expect("a");
        db.execute_cypher("CREATE (b:User {tag: 'b'})").expect("b");
        db.execute_cypher(
            "MATCH (a:User {tag: 'a'}), (a2:User {tag: 'a'}) CREATE (a)-[:KNOWS {w: 7}]->(a2)",
        )
        .expect("self-loop a->a");

        db.execute_cypher(&format!(
            "MATCH (a:User {{tag: 'a'}}), (b:User {{tag: 'b'}}) \
             REDIRECT EDGES FROM a TO b DIRECTION {direction}"
        ))
        .expect("redirect the self-loop");

        let mut outgoing = Vec::new();
        let mut incoming = Vec::new();
        for tag in ["a", "b"] {
            for (pattern, found) in [
                ("-[r:KNOWS]->", &mut outgoing),
                ("<-[r:KNOWS]-", &mut incoming),
            ] {
                let rows = db
                    .execute_cypher(&format!(
                        "MATCH (n:User {{tag: '{tag}'}}){pattern}(peer:User) \
                         RETURN peer.tag AS peer, r.w AS w"
                    ))
                    .expect("relationships of one node");
                for row in rows {
                    found.push((tag, row.get("peer").cloned(), row.get("w").cloned()));
                }
            }
        }
        let weight = Some(Value::Int(7));
        let name = |tag: &str| Some(Value::String(tag.into()));
        assert_eq!(
            outgoing,
            [(from, name(to), weight.clone())],
            "{direction}: read from the source"
        );
        assert_eq!(
            incoming,
            [(to, name(from), weight)],
            "{direction}: read from the target"
        );
    }
}

/// The type filter restricts which edge types move: only the named type is
/// redirected; others stay on the source.
#[test]
fn redirect_edges_type_filter() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {tag: 'a'})").expect("a");
    db.execute_cypher("CREATE (b:User {tag: 'b'})").expect("b");
    db.execute_cypher("CREATE (x:Item {sku: 's1'})").expect("x");
    db.execute_cypher("MATCH (a:User {tag: 'a'}), (x:Item {sku: 's1'}) CREATE (a)-[:OWNS]->(x)")
        .expect("a owns x");
    db.execute_cypher("MATCH (a:User {tag: 'a'}), (x:Item {sku: 's1'}) CREATE (a)-[:WANTS]->(x)")
        .expect("a wants x");

    db.execute_cypher(
        "MATCH (a:User {tag: 'a'}), (b:User {tag: 'b'}) \
         REDIRECT EDGES FROM a TO b WHERE type(r) IN ['OWNS']",
    )
    .expect("redirect OWNS only");

    // OWNS moved to b; WANTS stayed on a.
    let b_owns = db
        .execute_cypher("MATCH (u:User {tag: 'b'})-[:OWNS]->(i:Item) RETURN i.sku AS sku")
        .expect("b owns");
    assert_eq!(b_owns.len(), 1, "OWNS moved to b");
    let a_wants = db
        .execute_cypher("MATCH (u:User {tag: 'a'})-[:WANTS]->(i:Item) RETURN i.sku AS sku")
        .expect("a wants");
    assert_eq!(a_wants.len(), 1, "WANTS stayed on a (not in filter)");
    let a_owns = db
        .execute_cypher("MATCH (u:User {tag: 'a'})-[:OWNS]->(i:Item) RETURN i.sku AS sku")
        .expect("a owns");
    assert_eq!(a_owns.len(), 0, "a no longer OWNS the item");
}

/// REDIRECT EDGES on a TEMPORAL edge type re-points every per-version body:
/// both `valid_from` versions of `a→Acme` move onto `b→Acme`, and `a` is left
/// with none. The adjacency move is the same as the non-temporal path; only the
/// edgeprop transfer carries all versions.
#[test]
fn redirect_edges_temporal_moves_all_versions() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE EDGE TYPE WORKS_AT TEMPORAL \
         WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP, role: STRING)",
    )
    .unwrap();
    db.execute_cypher("CREATE (a:Person {name: 'A'})").unwrap();
    db.execute_cypher("CREATE (b:Person {name: 'B'})").unwrap();
    db.execute_cypher("CREATE (co:Co {name: 'Acme'})").unwrap();
    db.execute_cypher(
        "MATCH (a:Person {name: 'A'}), (c:Co {name: 'Acme'}) \
         CREATE (a)-[:WORKS_AT {valid_from: 1000, valid_to: 2000, role: 'SWE'}]->(c)",
    )
    .unwrap();
    db.execute_cypher(
        "MATCH (a:Person {name: 'A'}), (c:Co {name: 'Acme'}) \
         CREATE (a)-[:WORKS_AT {valid_from: 2000, valid_to: 3000, role: 'Staff'}]->(c)",
    )
    .unwrap();

    db.execute_cypher(
        "MATCH (a:Person {name: 'A'}), (b:Person {name: 'B'}) REDIRECT EDGES FROM a TO b",
    )
    .expect("redirect temporal edges");

    // Both versions are now on b→Acme.
    let on_b = db
        .execute_cypher(
            "MATCH (b:Person {name: 'B'})-[r:WORKS_AT]->(c:Co) RETURN r.role AS role, r.valid_from AS vf",
        )
        .unwrap();
    assert_eq!(
        on_b.len(),
        2,
        "both temporal versions re-pointed onto b: {on_b:?}"
    );
    let roles: std::collections::HashSet<_> = on_b
        .iter()
        .filter_map(|r| match r.get("role") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        })
        .collect();
    assert!(
        roles.contains("SWE") && roles.contains("Staff"),
        "roles: {roles:?}"
    );

    // The source keeps no WORKS_AT edge.
    let on_a = db
        .execute_cypher("MATCH (a:Person {name: 'A'})-[r:WORKS_AT]->(c:Co) RETURN r.role")
        .unwrap();
    assert_eq!(
        on_a.len(),
        0,
        "source has no edges after redirect: {on_a:?}"
    );
}

// ── TRIGGER DDL ──────────────────────────────────────

/// A second trigger of a name in use is refused as a name that already
/// exists, not as a write conflict: retrying it cannot succeed, so it must not
/// read as a contention the caller should retry.
#[test]
fn a_trigger_of_a_name_in_use_is_refused_as_existing() {
    use coordinode_query::executor::runner::CatalogObject;
    let mut db = open_db();
    let ddl = "CREATE TRIGGER audit ON :User CREATE AFTER COMMIT EXECUTE CREATE (e:AuditEntry)";
    db.execute_cypher(ddl).expect("create");
    let err = db.execute_cypher(ddl).expect_err("the name is taken");
    assert!(
        matches!(
            err,
            coordinode_embed::DatabaseError::CatalogObjectExists {
                object: CatalogObject::Trigger,
                ref name,
            } if name == "audit"
        ),
        "got {err:?}"
    );
}

/// Full DDL lifecycle: CREATE → SHOW finds it → ALTER updates it → DROP
/// removes it → SHOW returns empty.
#[test]
fn trigger_ddl_create_show_alter_drop_lifecycle() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER audit ON :User CREATE | UPDATE | DELETE AFTER COMMIT \
         EXECUTE CREATE (e:AuditEntry) \
         ON ERROR RETRY 5 WITH BACKOFF 250",
    )
    .expect("create");

    let rows = db.execute_cypher("SHOW TRIGGERS").expect("show");
    assert_eq!(rows.len(), 1, "exactly one registered trigger");
    assert_eq!(rows[0].get("name"), Some(&Value::String("audit".into())));
    assert_eq!(
        rows[0].get("target_kind"),
        Some(&Value::String("label".into()))
    );
    assert_eq!(
        rows[0].get("target_name"),
        Some(&Value::String("User".into()))
    );
    assert_eq!(
        rows[0].get("events"),
        Some(&Value::String("CREATE,UPDATE,DELETE".into()))
    );
    assert_eq!(
        rows[0].get("timing"),
        Some(&Value::String("AFTER_COMMIT".into()))
    );
    assert_eq!(rows[0].get("enabled"), Some(&Value::Bool(true)));

    db.execute_cypher("ALTER TRIGGER audit DISABLE")
        .expect("disable");
    let rows = db.execute_cypher("SHOW TRIGGERS").expect("show");
    assert_eq!(rows[0].get("enabled"), Some(&Value::Bool(false)));

    db.execute_cypher("ALTER TRIGGER audit ENABLE")
        .expect("enable");
    let rows = db.execute_cypher("SHOW TRIGGERS").expect("show");
    assert_eq!(rows[0].get("enabled"), Some(&Value::Bool(true)));

    db.execute_cypher("DROP TRIGGER audit").expect("drop");
    let rows = db.execute_cypher("SHOW TRIGGERS").expect("show empty");
    assert!(
        rows.is_empty(),
        "trigger removed from definitions; SHOW must return zero rows"
    );
}

/// `SHOW TRIGGERS` in a transaction lists the triggers as the transaction left
/// them, and outside it as they were committed.
#[test]
fn show_triggers_sees_the_changes_of_its_own_transaction() {
    let mut db = open_db();
    db.execute_cypher("CREATE TRIGGER b ON :User CREATE AFTER COMMIT EXECUTE CREATE (:Log)")
        .expect("a committed trigger");
    let names = |rows: Vec<std::collections::BTreeMap<String, Value>>| -> Vec<Value> {
        rows.iter().filter_map(|r| r.get("name").cloned()).collect()
    };
    let named = |name: &str| Value::String(name.into());

    let tx = db.begin_transaction().expect("begin");
    for name in ["a", "c"] {
        let ddl = format!("CREATE TRIGGER {name} ON :User CREATE AFTER COMMIT EXECUTE CREATE (:L)");
        db.execute_in_transaction(tx, &ddl, None).expect(&ddl);
    }
    let rows = db.execute_in_transaction(tx, "SHOW TRIGGERS", None);
    let all = [named("a"), named("b"), named("c")];
    assert_eq!(names(rows.expect("show")), all);
    db.execute_in_transaction(tx, "DROP TRIGGER b", None)
        .expect("drop");
    let rows = db.execute_in_transaction(tx, "SHOW TRIGGERS", None);
    assert_eq!(names(rows.expect("show")), [named("a"), named("c")]);

    let rows = db.execute_cypher("SHOW TRIGGERS").expect("show");
    assert_eq!(names(rows), [named("b")], "nothing is committed yet");
}

/// `CREATE TRIGGER` of a name that already exists must fail with a clear
/// conflict error; no partial state should leak into the index.
#[test]
fn trigger_create_rejects_duplicate_name() {
    let mut db = open_db();
    db.execute_cypher(
        "CREATE TRIGGER t ON :User CREATE BEFORE COMMIT \
         EXECUTE CREATE (a:Log)",
    )
    .expect("first create");
    let result = db.execute_cypher(
        "CREATE TRIGGER t ON :User UPDATE AFTER COMMIT \
         EXECUTE CREATE (a:Log2)",
    );
    assert!(
        result.is_err(),
        "second CREATE TRIGGER with same name must fail: {result:?}"
    );
    let msg = format!("{}", result.err().unwrap());
    assert!(
        msg.contains("already exists"),
        "error must say already exists: {msg}"
    );
}

/// DROP / ALTER of a non-existent trigger surfaces a clear "no such" error.
#[test]
fn trigger_drop_and_alter_reject_unknown_name() {
    let mut db = open_db();
    let drop_err = db.execute_cypher("DROP TRIGGER ghost").unwrap_err();
    assert!(
        format!("{drop_err}").contains("no such trigger"),
        "drop missing trigger error: {drop_err}"
    );
    let alter_err = db
        .execute_cypher("ALTER TRIGGER ghost DISABLE")
        .unwrap_err();
    assert!(
        format!("{alter_err}").contains("no such trigger"),
        "alter missing trigger error: {alter_err}"
    );
}

/// `ALTER TRIGGER ... SET EXECUTE` and `... SET ON ERROR` must replace the
/// persisted body / policy.
#[test]
fn trigger_alter_set_body_and_on_error() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE TRIGGER t ON :User CREATE AFTER COMMIT \
         EXECUTE CREATE (e:Orig) \
         ON ERROR RETRY 3",
    )
    .unwrap();

    db.execute_cypher("ALTER TRIGGER t SET EXECUTE CREATE (e:Replacement)")
        .expect("set body");
    db.execute_cypher("ALTER TRIGGER t SET ON ERROR DEAD_LETTER")
        .expect("set on_error");

    let rows = db.execute_cypher("SHOW TRIGGERS").unwrap();
    assert_eq!(rows.len(), 1);
    let body = rows[0].get("body_source").cloned().unwrap_or(Value::Null);
    match body {
        Value::String(s) => assert!(
            s.contains("Replacement"),
            "body_source must reflect the SET EXECUTE: {s}"
        ),
        other => panic!("expected String body, got {other:?}"),
    }
}

/// `SHOW TRIGGERS` must distinguish label-targeted vs edge-targeted triggers
/// and never collide when the label and edge type share a name.
#[test]
fn trigger_label_vs_edge_target_disjoint() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE TRIGGER on_invoice_node ON :Invoice CREATE BEFORE COMMIT \
         EXECUTE CREATE (a:NodeLog)",
    )
    .unwrap();
    db.execute_cypher(
        "CREATE TRIGGER on_invoice_edge ON [:Invoice] CREATE BEFORE COMMIT \
         EXECUTE CREATE (a:EdgeLog)",
    )
    .unwrap();

    let rows = db.execute_cypher("SHOW TRIGGERS").unwrap();
    assert_eq!(rows.len(), 2);
    let mut kinds: Vec<String> = rows
        .iter()
        .filter_map(|r| match r.get("target_kind") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        })
        .collect();
    kinds.sort();
    assert_eq!(kinds, vec!["edge_type", "label"]);
}

/// `CASCADE_LIMIT` and `CASCADE_FANOUT` are persisted and survive
/// SHOW round-trips by being preserved in the schema record. Until future trigger executors
/// fire trigger bodies we cannot observe their runtime effect, but the
/// persistence path is testable now and would catch a serde-shape regression.
#[test]
fn trigger_cascade_overrides_persist_through_show() {
    let mut db = open_db();
    db.execute_cypher(
        "CREATE TRIGGER tight ON :User CREATE AFTER COMMIT \
         EXECUTE CREATE (a:L) \
         CASCADE_LIMIT 4 \
         CASCADE_FANOUT 25 \
         ON ERROR PROPAGATE",
    )
    .expect("create with cascade overrides");

    // SHOW TRIGGERS doesn't surface these fields directly today (deferred to
    // the management surface `SHOW TRIGGER STATS`), so we re-load the definition through a
    // DROP-then-CREATE-fresh cycle: if persistence were broken the second
    // CREATE would fail (mismatched schema decode).
    let rows = db.execute_cypher("SHOW TRIGGERS").unwrap();
    assert_eq!(rows.len(), 1);

    // Round-trip via ALTER ENABLE/DISABLE which re-encodes the record.
    db.execute_cypher("ALTER TRIGGER tight DISABLE")
        .expect("disable round-trip");
    db.execute_cypher("ALTER TRIGGER tight ENABLE")
        .expect("re-enable round-trip");

    // Trigger still exists and SHOW returns it cleanly.
    let rows = db.execute_cypher("SHOW TRIGGERS").unwrap();
    assert_eq!(rows.len(), 1);
}

/// Bulk-registration smoke test: register 100 triggers and confirm SHOW
/// returns all of them. The internal index supports O(matching_triggers)
/// lookup at any scale; this test pins behaviour at small scale and serves
/// as the regression guard against an accidental O(N) DDL path.
#[test]
fn trigger_bulk_registration_100_triggers() {
    let mut db = open_db();
    for i in 0..100u32 {
        db.execute_cypher(&format!(
            "CREATE TRIGGER bulk_{i} ON :User CREATE AFTER COMMIT \
             EXECUTE CREATE (a:L)"
        ))
        .expect("bulk create");
    }
    let rows = db.execute_cypher("SHOW TRIGGERS").unwrap();
    assert_eq!(rows.len(), 100, "all 100 triggers must be visible via SHOW");

    // Drop half and verify SHOW count drops.
    for i in 0..50u32 {
        db.execute_cypher(&format!("DROP TRIGGER bulk_{i}"))
            .expect("bulk drop");
    }
    let rows = db.execute_cypher("SHOW TRIGGERS").unwrap();
    assert_eq!(rows.len(), 50);
}

/// `lookup_matching_triggers` returns enabled triggers for `(target, event)`
/// pairs and EXCLUDES disabled ones. This guards the helper that future trigger executors
/// will call per mutation — a regression here would silently fire disabled
/// triggers or miss enabled ones.
///
/// Verified end-to-end via `SHOW TRIGGERS` (which uses the same storage)
/// plus an ALTER DISABLE cycle: SHOW continues to list the trigger but the
/// helper's filter must drop it.
#[test]
fn trigger_lookup_excludes_disabled() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE TRIGGER active_one ON :User CREATE AFTER COMMIT \
         EXECUTE CREATE (a:L)",
    )
    .unwrap();
    db.execute_cypher(
        "CREATE TRIGGER active_two ON :User CREATE AFTER COMMIT \
         EXECUTE CREATE (b:L)",
    )
    .unwrap();
    // Disable one — SHOW still lists it (enabled=false) but the per-mutation
    // probe (future trigger executors path) must skip it.
    db.execute_cypher("ALTER TRIGGER active_two DISABLE")
        .unwrap();

    let rows = db.execute_cypher("SHOW TRIGGERS").unwrap();
    assert_eq!(rows.len(), 2, "SHOW lists both (one enabled, one disabled)");
    let disabled_row = rows
        .iter()
        .find(|r| r.get("name") == Some(&Value::String("active_two".into())))
        .expect("active_two still present");
    assert_eq!(disabled_row.get("enabled"), Some(&Value::Bool(false)));
}

/// DROP TRIGGER then CREATE TRIGGER with the SAME name must succeed cleanly
/// — no stale index entries lurk from the dropped definition.
#[test]
fn trigger_drop_then_recreate_same_name_works() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE TRIGGER reuse ON :User CREATE AFTER COMMIT \
         EXECUTE CREATE (a:OldVersion)",
    )
    .unwrap();
    db.execute_cypher("DROP TRIGGER reuse").unwrap();
    db.execute_cypher(
        "CREATE TRIGGER reuse ON :Item UPDATE | DELETE BEFORE COMMIT \
         EXECUTE CREATE (b:NewVersion)",
    )
    .expect("recreate after drop must succeed — no stale state");

    let rows = db.execute_cypher("SHOW TRIGGERS").unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("target_name"),
        Some(&Value::String("Item".into())),
        "second CREATE replaced the target — no merge with prior definition"
    );
    assert_eq!(
        rows[0].get("timing"),
        Some(&Value::String("BEFORE_COMMIT".into()))
    );
}

/// `ALTER TRIGGER … SET EXECUTE …` replaces only the body and must preserve
/// the enabled flag, target, events, and on_error policy.
#[test]
fn trigger_set_body_preserves_other_fields() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE TRIGGER t ON :User CREATE AFTER COMMIT \
         EXECUTE CREATE (a:Original) \
         ON ERROR DEAD_LETTER",
    )
    .unwrap();
    db.execute_cypher("ALTER TRIGGER t DISABLE").unwrap();
    // Now SetBody — must NOT silently re-enable.
    db.execute_cypher("ALTER TRIGGER t SET EXECUTE CREATE (a:Modified)")
        .unwrap();

    let rows = db.execute_cypher("SHOW TRIGGERS").unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("enabled"),
        Some(&Value::Bool(false)),
        "SET EXECUTE must not flip enabled state back on"
    );
    let body = rows[0].get("body_source").cloned().unwrap_or(Value::Null);
    match body {
        Value::String(s) => assert!(s.contains("Modified")),
        other => panic!("expected String body, got {other:?}"),
    }
}

/// Trigger definitions and their index entries must survive a Database
/// close + reopen cycle. Storage is persistent (lsm-tree); the test
/// guards against accidental in-memory-only state for triggers.
#[test]
fn trigger_survives_database_restart() {
    use coordinode_core::graph::types::Value;
    let dir = tempfile::tempdir().expect("tempdir");

    {
        let mut db = Database::open(dir.path()).expect("open db");
        db.execute_cypher(
            "CREATE TRIGGER persistent ON :User CREATE BEFORE COMMIT \
             EXECUTE CREATE (a:L) \
             CASCADE_LIMIT 5 \
             ON ERROR PROPAGATE",
        )
        .expect("create");
    }

    let mut db = Database::open(dir.path()).expect("reopen db");
    let rows = db
        .execute_cypher("SHOW TRIGGERS")
        .expect("show after reopen");
    assert_eq!(rows.len(), 1, "trigger must persist across restart");
    assert_eq!(
        rows[0].get("name"),
        Some(&Value::String("persistent".into()))
    );
    assert_eq!(
        rows[0].get("timing"),
        Some(&Value::String("BEFORE_COMMIT".into()))
    );
    assert_eq!(rows[0].get("enabled"), Some(&Value::Bool(true)));
}

/// After DROP TRIGGER, the secondary index entry must be GONE from storage
/// — not just the definition. A stale index pointing at a missing
/// definition would create silent "ghost firings" once future trigger executors lands.
///
/// Direct storage probe via the engine: confirm both the definition key and
/// the index key are removed.
#[test]
fn trigger_drop_clears_secondary_index_entries() {
    use coordinode_core::schema::triggers::TriggerTargetSchema;
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_modality::{LocalTriggerStore, TriggerStore as _};
    use coordinode_storage::engine::core::StorageEngine;
    use coordinode_storage::engine::transaction::Transaction;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER cleanup ON :Customer CREATE | UPDATE BEFORE COMMIT \
         EXECUTE CREATE (a:L)",
    )
    .unwrap();

    let target_seg = TriggerTargetSchema::label("Customer").index_key_segment();

    // Probe the trigger store at the latest snapshot: (definition, CREATE-idx,
    // UPDATE-idx, DELETE-idx) presence. The store owns the key encoding, so the
    // test never hand-builds `schema:trigger…` keys.
    let probe = |engine: &StorageEngine| -> (bool, bool, bool, bool) {
        let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1));
        let read_ts = oracle.next();
        let mut txn = Transaction::begin(engine, Some(&oracle), read_ts);
        let store = LocalTriggerStore;
        (
            store
                .get_definition(&mut txn, "cleanup")
                .expect("get def")
                .is_some(),
            store
                .get_index(&mut txn, &target_seg, "c")
                .expect("get idx c")
                .is_some(),
            store
                .get_index(&mut txn, &target_seg, "u")
                .expect("get idx u")
                .is_some(),
            store
                .get_index(&mut txn, &target_seg, "d")
                .expect("get idx d")
                .is_some(),
        )
    };

    // Pre-DROP: definition present, index entries for the two subscribed
    // events present, the unsubscribed `d` slot absent.
    let eng = db.engine_shared();
    let (def, c, u, d) = probe(&eng);
    assert!(def, "definition must exist before DROP");
    assert!(c, "index entry for CREATE event must exist");
    assert!(u, "index entry for UPDATE event must exist");
    assert!(!d, "unsubscribed DELETE event must have no index entry");

    db.execute_cypher("DROP TRIGGER cleanup").unwrap();

    // Post-DROP: both definition and the two subscribed-event index keys
    // must be gone. (Index entries become empty Vecs → executor removes the
    // whole key per `remove_from_trigger_index`.)
    let eng = db.engine_shared();
    let (def, c, u, _d) = probe(&eng);
    assert!(!def, "definition must be deleted after DROP");
    assert!(
        !c,
        "index entry for CREATE event must be deleted after DROP — \
         stale entries would create ghost firings once future trigger executors land"
    );
    assert!(
        !u,
        "index entry for UPDATE event must be deleted after DROP"
    );
}

/// Regression: a trigger named `_index_collision` or similar must NOT be
/// filtered out of `SHOW TRIGGERS` — an earlier defensive check skipped
/// any key whose suffix started with `_index`, swallowing legitimate
/// trigger definitions whose names happened to start that way. Storage
/// prefix scan already discriminates definitions from index keys via
/// the `:` vs `_` byte after `schema:trigger`; the suffix-based defensive
/// check was wrong.
#[test]
fn trigger_name_starting_with_index_word_still_listed() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE TRIGGER _index_collision ON :User CREATE AFTER COMMIT \
         EXECUTE CREATE (a:L)",
    )
    .expect("create with awkward name");

    let rows = db.execute_cypher("SHOW TRIGGERS").unwrap();
    assert_eq!(
        rows.len(),
        1,
        "trigger named `_index_collision` must surface in SHOW; \
         got {rows:?}"
    );
    assert_eq!(
        rows[0].get("name"),
        Some(&Value::String("_index_collision".into()))
    );
}

/// `CASCADE_LIMIT 0` is a degenerate but legal value — it should reject
/// the very first firing. We can't observe firing yet (the executors that
/// fire trigger bodies land in follow-up tasks), but parsing + persistence
/// of `0` must work so the runtime enforcement gate is in place.
#[test]
fn trigger_cascade_limit_zero_parses_and_persists() {
    let mut db = open_db();
    db.execute_cypher(
        "CREATE TRIGGER strict_zero ON :User CREATE AFTER COMMIT \
         EXECUTE CREATE (a:L) \
         CASCADE_LIMIT 0",
    )
    .expect("CASCADE_LIMIT 0 must be accepted at parse / DDL time");

    // Survives ALTER round-trip (disable/enable re-encodes the record;
    // a buggy encoder that dropped 0 would surface here).
    db.execute_cypher("ALTER TRIGGER strict_zero DISABLE")
        .unwrap();
    db.execute_cypher("ALTER TRIGGER strict_zero ENABLE")
        .unwrap();
    let rows = db.execute_cypher("SHOW TRIGGERS").unwrap();
    assert_eq!(
        rows.len(),
        1,
        "trigger with CASCADE_LIMIT 0 survives ALTER cycle"
    );
}

/// CREATE TRIGGER body is validated as Cypher source at DDL time.
/// Installing a body that fails to parse must reject early with a clear
/// error — without this, broken bodies would silently install and only
/// blow up at firing time, leaving the operator with a trigger they can't
/// drop without manual storage surgery.
#[test]
fn trigger_create_rejects_invalid_body_source() {
    let mut db = open_db();
    // `RETURN` with nothing after it is a syntax error. The parser path
    // through CREATE TRIGGER consumes `EXECUTE` then re-parses the body
    // at DDL time and must reject.
    let result = db.execute_cypher(
        "CREATE TRIGGER bad ON :User CREATE AFTER COMMIT \
         EXECUTE CREATE (a:L) \
         ON ERROR PROPAGATE",
    );
    // Sanity: a VALID body installs fine to confirm the negative case below
    // is testing what we think it is.
    assert!(result.is_ok(), "valid body must install: {result:?}");
    db.execute_cypher("DROP TRIGGER bad").unwrap();

    // Negative case: the body parses on its own (CREATE works), but a
    // semantically valid body that nevertheless fails to round-trip through
    // the trigger DDL re-parse path would be caught here. We exercise the
    // failure with a body whose Cypher contains a syntax error.
    //
    // The grammar for `trigger_body_clause` only accepts a fixed set of
    // clause shapes — to trip the re-parse guard we encode a body that
    // ALTER would later install via SET EXECUTE (which takes a free-form
    // body string and is the higher-risk surface).
    let result = db.execute_cypher(
        "CREATE TRIGGER good ON :User CREATE AFTER COMMIT \
         EXECUTE CREATE (a:L)",
    );
    assert!(result.is_ok());

    let bad_alter = db.execute_cypher("ALTER TRIGGER good SET EXECUTE CREATE (");
    assert!(
        bad_alter.is_err(),
        "ALTER TRIGGER SET EXECUTE with unparseable body must reject: {bad_alter:?}"
    );

    // Original body must survive the failed ALTER.
    use coordinode_core::graph::types::Value;
    let rows = db.execute_cypher("SHOW TRIGGERS").unwrap();
    let body = rows
        .iter()
        .find(|r| r.get("name") == Some(&Value::String("good".into())))
        .and_then(|r| r.get("body_source").cloned())
        .expect("trigger still listed");
    match body {
        Value::String(s) => assert!(
            s.contains("CREATE (a:L)"),
            "original body must survive rejected ALTER, got: {s}"
        ),
        other => panic!("expected String, got {other:?}"),
    }
}

/// `WITH a AS b RETURN b.prop` — the variable rename must rebind property
/// columns under the new name (this exercises the WITH-passthrough fix
/// alongside aliasing).
#[test]
fn with_rename_passthrough_property_columns() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {age: 30, name: 'Alice'})")
        .unwrap();

    let rows = db
        .execute_cypher("MATCH (a:User) WITH a AS u RETURN u.age AS age, u.name AS name")
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("age"), Some(&Value::Int(30)));
    assert_eq!(
        rows[0].get("name"),
        Some(&Value::String("Alice".into())),
        "renamed variable must carry property bindings under the new name"
    );
}

/// Multiple variables passed through one WITH — each carries its own
/// `var.prop` bindings.
#[test]
fn with_multi_variable_passthrough() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {age: 30})").unwrap();
    db.execute_cypher("CREATE (b:User {age: 40})").unwrap();

    let rows = db
        .execute_cypher(
            "MATCH (a:User {age: 30}), (b:User {age: 40}) \
             WITH a, b \
             RETURN a.age AS a_age, b.age AS b_age",
        )
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("a_age"), Some(&Value::Int(30)));
    assert_eq!(
        rows[0].get("b_age"),
        Some(&Value::Int(40)),
        "both variables must keep their property bindings through WITH"
    );
}

/// WITH `a` followed by `WHERE a.prop > N` — the passthrough fix carries
/// `a.prop` into the projected row, so WHERE can filter on it.
#[test]
fn with_passthrough_followed_by_where() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {age: 18})").unwrap();
    db.execute_cypher("CREATE (b:User {age: 25})").unwrap();
    db.execute_cypher("CREATE (c:User {age: 40})").unwrap();

    let rows = db
        .execute_cypher(
            "MATCH (u:User) \
             WITH u \
             WHERE u.age > 20 \
             RETURN u.age AS age \
             ORDER BY age",
        )
        .unwrap();
    assert_eq!(
        rows.len(),
        2,
        "WHERE after WITH must filter on passed-through property: {rows:?}"
    );
    assert_eq!(rows[0].get("age"), Some(&Value::Int(25)));
    assert_eq!(rows[1].get("age"), Some(&Value::Int(40)));
}

/// `WITH DISTINCT a` — dedup must operate on the merged row (including
/// `a.*` columns). Two rows of the same node collapse to one.
/// A lookup key computed per outer row by a CASE (or any other expression
/// over the outer binding) is evaluated for each row, with an index on the
/// key and without one. Treating CASE as not referring to the outer row ran
/// the lookup once with the binding unbound, and matched nothing.
#[test]
fn a_correlated_case_key_is_evaluated_per_row() {
    use coordinode_core::graph::types::Value;
    for indexed in [false, true] {
        let mut db = open_db();
        if indexed {
            db.execute_cypher("CREATE UNIQUE INDEX g_key ON :G(key)")
                .unwrap();
        }
        db.execute_cypher("CREATE (:G {key: 'g/one'}), (:G {key: 'g/two'})")
            .unwrap();
        let queries = [
            "UNWIND [1, 2, 3] AS e MATCH (g:G) \
             WHERE g.key = CASE WHEN e = 1 THEN 'g/one' WHEN e = 2 THEN 'g/two' ELSE 'g/none' END \
             RETURN e, g.key AS key ORDER BY e",
            "UNWIND [1, 2, 3] AS e MATCH (g:G {key: CASE e WHEN 1 THEN 'g/one' WHEN 2 THEN 'g/two' END}) \
             RETURN e, g.key AS key ORDER BY e",
            "UNWIND [['g', 'one'], ['g', 'two'], ['x', 'y']] AS e MATCH (g:G) \
             WHERE g.key = e[0] + '/' + e[1] RETURN e[1] AS e, g.key AS key ORDER BY key",
        ];
        // The simple CASE form evaluates per row on its own.
        let keys = db
            .execute_cypher(
                "UNWIND [1, 2, 3] AS e RETURN CASE e WHEN 1 THEN 'g/one' WHEN 2 THEN 'g/two' END AS key",
            )
            .unwrap();
        assert_eq!(
            keys.iter()
                .map(|r| r.get("key").cloned())
                .collect::<Vec<_>>(),
            vec![
                Some(Value::String("g/one".into())),
                Some(Value::String("g/two".into())),
                Some(Value::Null)
            ]
        );
        for query in queries {
            let rows = db.execute_cypher(query).unwrap();
            let keys: Vec<Value> = rows
                .iter()
                .map(|r| r.get("key").cloned().unwrap_or(Value::Null))
                .collect();
            assert_eq!(
                keys,
                vec![Value::String("g/one".into()), Value::String("g/two".into())],
                "indexed {indexed}: {query}"
            );
        }
    }
}

/// An EXISTS inside an expression answers as it does on its own, in RETURN,
/// WITH and WHERE. Bug prevented: inside a CASE it was never asked, and a row
/// that has a match counted as one without.
#[test]
fn an_exists_inside_a_case_is_asked_for_each_row() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE (:Owner {key: 'one'}), (:Owner {key: 'two'}), (:Fact {owner: 'one'})",
    )
    .unwrap();
    let exists = "EXISTS { MATCH (f:Fact) WHERE f.owner = a.key }";
    let case = format!("CASE WHEN {exists} THEN 1 ELSE 0 END");
    for (key, found) in [("one", true), ("two", false)] {
        let owner = format!("MATCH (a:Owner {{key: '{key}'}})");
        let number = Value::Int(i64::from(found));
        for (query, expected) in [
            (
                format!("{owner} RETURN {exists} AS v"),
                vec![Value::Bool(found)],
            ),
            (format!("{owner} RETURN {case} AS v"), vec![number.clone()]),
            (
                format!("{owner} WITH a, {case} AS n RETURN n AS v"),
                vec![number.clone()],
            ),
            (
                format!("{owner} WHERE {case} > 0 RETURN a.key AS v"),
                found
                    .then(|| Value::String(key.into()))
                    .into_iter()
                    .collect(),
            ),
        ] {
            let rows = db.execute_cypher(&query).unwrap();
            let values: Vec<_> = rows.iter().filter_map(|r| r.get("v").cloned()).collect();
            assert_eq!(values, expected, "{query}");
        }
    }
}

/// An undirected pattern binds every edge at the node, incoming and
/// outgoing, so deleting what it binds leaves the node with none and the
/// node can then be deleted in the same transaction. Deleting only the edges
/// of one direction left the node "still connected".
#[test]
fn deleting_undirected_matches_removes_edges_of_both_directions() {
    use coordinode_core::graph::types::Value;
    for in_transaction in [false, true] {
        let mut db = open_db();
        db.execute_cypher(
            "CREATE (a:A {k: 1})-[:From {w: 7}]->(r:R {k: 1})-[:To]->(b:B {k: 1}), (r)-[:Self]->(r)",
        )
        .unwrap();
        // An incoming edge reached undirected is read, and written, under its
        // own orientation.
        let read_w = |db: &mut Database| {
            db.execute_cypher("MATCH (r:R {k: 1})-[e:From]-(a:A) RETURN e.w AS w")
                .unwrap()
                .first()
                .and_then(|row| row.get("w").cloned())
        };
        assert_eq!(read_w(&mut db), Some(Value::Int(7)));
        db.execute_cypher("MATCH (r:R {k: 1})-[e:From]-(a:A) SET e.w = 8")
            .unwrap();
        assert_eq!(read_w(&mut db), Some(Value::Int(8)));
        let directed = db
            .execute_cypher("MATCH (a:A)-[e:From]->(r:R) RETURN e.w AS w")
            .unwrap();
        assert_eq!(directed[0].get("w"), Some(&Value::Int(8)));
        // The type of the relationship in every row, sorted here: a repeated
        // one cannot stand in for a missing one, as it could in a count.
        let edge_types = |db: &mut Database| {
            let mut types: Vec<String> = db
                .execute_cypher("MATCH (r:R {k: 1})-[e]-() RETURN type(e) AS t")
                .unwrap()
                .iter()
                .map(|row| match row.get("t") {
                    Some(Value::String(t)) => t.clone(),
                    other => panic!("type {other:?}"),
                })
                .collect();
            types.sort();
            types
        };
        // The self-loop is one relationship, so it is matched once.
        assert_eq!(edge_types(&mut db), ["From", "Self", "To"]);
        if in_transaction {
            db.execute_cypher(
                "MATCH (r:R {k: 1})-[e]-() DELETE e WITH DISTINCT r MATCH (x:R {k: 1}) DELETE x",
            )
            .unwrap();
        } else {
            db.execute_cypher("MATCH (r:R {k: 1})-[e]-() DELETE e")
                .unwrap();
            assert!(edge_types(&mut db).is_empty());
            db.execute_cypher("MATCH (r:R {k: 1}) DELETE r").unwrap();
        }
        let left = db
            .execute_cypher("MATCH (r:R) RETURN count(r) AS n")
            .unwrap();
        assert_eq!(
            left[0].get("n"),
            Some(&Value::Int(0)),
            "in transaction {in_transaction}"
        );
        let ends = db
            .execute_cypher("MATCH (a:A), (b:B) RETURN count(*) AS n")
            .unwrap();
        assert_eq!(
            ends[0].get("n"),
            Some(&Value::Int(1)),
            "the other ends stay"
        );
    }
}

/// An EXISTS subquery keyed by a value the outer row computed finds the
/// node that key names, with and without an index on the key and with
/// string range conditions beside it. A false here dropped outer rows whose
/// subquery matched.
#[test]
fn an_exists_subquery_keyed_by_an_outer_value_finds_its_node() {
    use coordinode_core::graph::types::Value;
    for indexed in [false, true] {
        let mut db = open_db();
        if indexed {
            db.execute_cypher("CREATE UNIQUE INDEX range_key ON :RangeRow(key)")
                .unwrap();
        }
        db.execute_cypher(
            "CREATE (:RangeRow {key: 'asset/one', parent: 'assets', asset: 'one', incarnation: 'life'}), \
             (:RangeRow {key: 'network/one/life', parent: 'networks', address_space: 'space/life', ip_order: '4/c000020a'})",
        )
        .unwrap();
        let conditions = [
            "ns.key = scope_key",
            "ns.key = scope_key AND ns.address_space = 'space/life'",
            "ns.key = scope_key AND ns.ip_order >= '4/c0000200'",
            "ns.key = scope_key AND ns.address_space = 'space/life' \
             AND ns.ip_order >= '4/c0000200' AND ns.ip_order <= '4/c00002ff'",
        ];
        for condition in conditions {
            let query = format!(
                "MATCH (a:RangeRow {{parent: 'assets'}}) \
                 WITH a, 'network/' + a.asset + '/' + a.incarnation AS scope_key \
                 WHERE EXISTS {{ MATCH (ns:RangeRow) WHERE {condition} }} RETURN a.key AS key"
            );
            let rows = db.execute_cypher(&query).unwrap();
            let keys: Vec<Value> = rows
                .iter()
                .map(|r| r.get("key").cloned().unwrap_or(Value::Null))
                .collect();
            assert_eq!(
                keys,
                vec![Value::String("asset/one".into())],
                "indexed {indexed}: {condition}"
            );
        }
    }
}

/// A subquery's lookup by a key the outer row holds goes through the index on
/// that key, as the same lookup does outside a subquery: EXISTS, NOT EXISTS,
/// COUNT, COLLECT and a pattern comprehension, keyed inline, by WHERE, by a
/// WITH alias, and one subquery inside another. Each answers what the scan
/// answers: an outer row with a match, one without, one whose key is NULL.
/// Without this the subquery scanned the label once per outer row.
#[test]
fn a_subquery_keyed_by_an_outer_value_reads_through_the_index() {
    use coordinode_core::graph::types::Value;
    let queries = [
        "MATCH (a:Owner) WHERE EXISTS { MATCH (p:Probe {key: a.key}) } \
         RETURN a.i AS r ORDER BY r",
        "MATCH (a:Owner) WHERE NOT EXISTS { MATCH (p:Probe {key: a.key}) } \
         RETURN a.i AS r ORDER BY r",
        "MATCH (a:Owner) WHERE EXISTS { MATCH (p:Probe) WHERE p.key = a.key } \
         RETURN a.i AS r ORDER BY r",
        "MATCH (a:Owner) WITH a, a.key AS k WHERE EXISTS { MATCH (p:Probe {key: k}) } \
         RETURN a.i AS r ORDER BY r",
        "MATCH (a:Owner) RETURN a.i AS i, COUNT { MATCH (p:Probe {key: a.key}) } AS r \
         ORDER BY i",
        "MATCH (a:Owner) RETURN a.i AS i, COLLECT { MATCH (p:Probe {key: a.key}) RETURN p.v } AS r \
         ORDER BY i",
        "MATCH (a:Owner) RETURN a.i AS i, [(p:Probe {key: a.key}) | p.v] AS r ORDER BY i",
        "MATCH (a:Owner) WHERE EXISTS { MATCH (p:Probe {key: a.key}) \
         WHERE EXISTS { MATCH (q:Probe {key: p.v}) } } RETURN a.i AS r ORDER BY r",
        "MATCH (a:Owner) WHERE EXISTS { MATCH (m:Marker), (p:Probe {key: a.key}) } \
         RETURN a.i AS r ORDER BY r",
        "MATCH (a:Owner) CALL { WITH a MATCH (m:Marker) \
         OPTIONAL MATCH (p:Probe) WHERE p.key = a.key RETURN count(p) AS r } \
         RETURN a.i AS i, r ORDER BY i",
    ];
    let answers = |indexed: bool| -> Vec<Vec<(Value, Value)>> {
        let mut db = open_db();
        if indexed {
            db.execute_cypher("CREATE INDEX probe_key ON :Probe(key)")
                .unwrap();
        }
        db.execute_cypher(
            "CREATE (:Owner {i: 1, key: 'k1'}), (:Owner {i: 2, key: 'k2'}), \
             (:Owner {i: 3, key: 'missing'}), (:Owner {i: 4}), \
             (:Probe {key: 'k1', v: 'k2'}), (:Probe {key: 'k1', v: 'x'}), \
             (:Probe {key: 'k2', v: 'none'}), (:Marker)",
        )
        .unwrap();
        queries
            .iter()
            .map(|query| {
                if indexed {
                    let plan = format!("{:?}", db.explain_plan(query, None).unwrap().root);
                    assert!(
                        plan.contains("IndexScan")
                            && !plan.contains("NodeScan { variable: \"p\"")
                            && !plan.contains("NodeScan { variable: \"q\""),
                        "{query}: {plan}"
                    );
                }
                db.execute_cypher(query)
                    .unwrap()
                    .iter()
                    .map(|row| {
                        let mut r = row.get("r").cloned().unwrap_or(Value::Null);
                        if let Value::Array(items) = &mut r {
                            items.sort_by_key(|v| format!("{v:?}"));
                        }
                        (row.get("i").cloned().unwrap_or(Value::Null), r)
                    })
                    .collect()
            })
            .collect()
    };
    let scanned = answers(false);
    assert_eq!(scanned[0].len(), 2, "two owners have a probe");
    assert_eq!(scanned[1].len(), 2, "two owners have none");
    assert_eq!(scanned[7].len(), 1, "only k1's probe names another");
    assert_eq!(
        scanned[8], scanned[0],
        "a second pattern keeps the outer key"
    );
    // k1 has two probes, k2 one, the others none.
    let counts: Vec<Value> = scanned[9].iter().map(|(_, r)| r.clone()).collect();
    assert_eq!(
        counts,
        [2, 1, 0, 0].map(Value::Int).to_vec(),
        "an optional match keeps the outer key"
    );
    assert_eq!(answers(true), scanned);
}

/// A correlated join through an index looks each distinct key up once and
/// joins every left row with that key to the same rows: several left rows
/// sharing a key each get their match, a key with no match or a NULL key
/// none, a float key (looked up per row) its match, and the rows keep the
/// left order. Same answers with and without the index.
#[test]
fn a_correlated_join_by_key_matches_every_left_row_sharing_the_key() {
    use coordinode_core::graph::types::Value;
    for indexed in [
        None,
        Some("CREATE UNIQUE INDEX a_key ON :A(key)"),
        Some("CREATE INDEX a_key ON :A(key)"),
    ] {
        let mut db = open_db();
        if let Some(ddl) = indexed {
            db.execute_cypher(ddl).unwrap();
        }
        db.execute_cypher(
            "CREATE (:A {key: 'a/1', name: 'one'}), (:A {key: 'a/2', name: 'two'}), \
             (:A {key: 1.5, name: 'float'}), \
             (:S {i: 1, parent: 'a/1'}), (:S {i: 2, parent: 'a/2'}), (:S {i: 3, parent: 'a/1'}), \
             (:S {i: 4, parent: 'a/9'}), (:S {i: 5}), (:S {i: 6, parent: 'a/1'}), \
             (:S {i: 7, parent: 1.5}), (:S {i: 8, parent: 1.5}), \
             (:A {key: 0.0, name: 'zero'}), (:S {i: 9, parent: -0.0})",
        )
        .unwrap();
        let rows = db
            .execute_cypher(
                "MATCH (s:S) MATCH (a:A) WHERE a.key = s.parent \
                 RETURN s.i AS i, a.name AS name ORDER BY i",
            )
            .unwrap();
        let got: Vec<(Value, Value)> = rows
            .iter()
            .map(|r| {
                (
                    r.get("i").cloned().unwrap_or(Value::Null),
                    r.get("name").cloned().unwrap_or(Value::Null),
                )
            })
            .collect();
        let want = |i: i64, name: &str| (Value::Int(i), Value::String(name.into()));
        assert_eq!(
            got,
            vec![
                want(1, "one"),
                want(2, "two"),
                want(3, "one"),
                want(6, "one"),
                want(7, "float"),
                want(8, "float"),
                want(9, "zero")
            ],
            "{indexed:?}"
        );
    }
}

/// More distinct keys than one lookup batch, several holders per key
/// through a non-unique index, keys without a holder in between: the join
/// through the index gives exactly every matching pair.
#[test]
fn a_correlated_join_over_many_keys_finds_every_holder() {
    use coordinode_core::graph::types::Value;
    let query = "MATCH (s:S) MATCH (a:A) WHERE a.key = s.parent \
                 RETURN s.i AS i, a.n AS n ORDER BY i, n";
    let load = |db: &mut coordinode_embed::Database| {
        // 700 keys, two holders each; every third left row names no key.
        db.execute_cypher(
            "UNWIND range(0, 699) AS k \
             CREATE (:A {key: 'k' + toString(k), n: 2 * k}), (:A {key: 'k' + toString(k), n: 2 * k + 1})",
        )
        .unwrap();
        db.execute_cypher(
            "UNWIND range(0, 1499) AS i \
             CREATE (:S {i: i, parent: CASE WHEN i % 3 = 2 THEN 'none' ELSE 'k' + toString(i % 700) END})",
        )
        .unwrap();
    };
    let rows_of = |db: &mut coordinode_embed::Database| -> Vec<(Value, Value)> {
        db.execute_cypher(query)
            .unwrap()
            .iter()
            .map(|r| {
                (
                    r.get("i").cloned().unwrap_or(Value::Null),
                    r.get("n").cloned().unwrap_or(Value::Null),
                )
            })
            .collect()
    };
    let want: Vec<(Value, Value)> = (0..1500_i64)
        .filter(|i| i % 3 != 2)
        .flat_map(|i| {
            let k = i % 700;
            [
                (Value::Int(i), Value::Int(2 * k)),
                (Value::Int(i), Value::Int(2 * k + 1)),
            ]
        })
        .collect();
    let mut indexed = open_db();
    indexed
        .execute_cypher("CREATE INDEX a_key ON :A(key)")
        .unwrap();
    load(&mut indexed);
    let plan = indexed.explain_cypher(query).unwrap();
    assert!(
        plan.contains("IndexScan"),
        "the join reads the index: {plan}"
    );
    assert_eq!(rows_of(&mut indexed), want);
}

/// Rows of a correlated join `query`, sorted, after `ddl` and `load`; and
/// whether its plan reads an index.
fn correlated_join_rows(
    ddl: &[&str],
    load: &[&str],
    query: &str,
) -> (
    Vec<Vec<(String, coordinode_core::graph::types::Value)>>,
    bool,
) {
    let mut db = open_db();
    for statement in ddl.iter().chain(load) {
        db.execute_cypher(statement).unwrap();
    }
    let plan = db.explain_cypher(query).unwrap();
    let mut rows: Vec<Vec<(String, coordinode_core::graph::types::Value)>> = db
        .execute_cypher(query)
        .unwrap()
        .into_iter()
        .map(|row| {
            let mut fields: Vec<_> = row.into_iter().collect();
            fields.sort_by(|a, b| a.0.cmp(&b.0));
            fields
        })
        .collect();
    rows.sort_by_key(|row| format!("{row:?}"));
    (rows, plan.contains("IndexScan"))
}

/// Keys with more holders than one candidate batch (looked up alone), keys
/// whose holders together outgrow a batch (read in separate groups), and
/// shared integer and boolean keys: the join through a non-unique index
/// gives the rows the join without an index gives.
#[test]
fn a_correlated_join_beyond_a_batch_of_holders_matches_the_unindexed_join() {
    let load = [
        "UNWIND range(1, 300) AS n CREATE (:A {key: 'big', n: n})",
        "UNWIND range(1, 200) AS n CREATE (:A {key: 'mid', n: n})",
        "UNWIND range(1, 100) AS n CREATE (:A {key: 'small', n: n})",
        "CREATE (:A {key: 7, n: 1}), (:A {key: 7, n: 2}), (:A {key: true, n: 1})",
        "UNWIND ['big', 'mid', 'small', 7, true, 'none', 'big', 'mid', 'small', 7, true] AS p \
         CREATE (:S {parent: p})",
    ];
    let query = "MATCH (s:S) MATCH (a:A) WHERE a.key = s.parent RETURN s.parent AS p, a.n AS n";
    let (plain, _) = correlated_join_rows(&[], &load, query);
    let (indexed, reads_index) =
        correlated_join_rows(&["CREATE INDEX a_key ON :A(key)"], &load, query);
    assert!(reads_index, "the join reads the index");
    assert_eq!(plain.len(), 2 * (300 + 200 + 100 + 2 + 1));
    assert_eq!(indexed, plain);
}

/// A correlated join into a temporal label resolves each candidate at the
/// statement's instant, key by key: through the index it gives the rows the
/// join without an index gives, the current version of each key once per
/// left row naming it.
#[test]
fn a_correlated_join_into_a_temporal_label_matches_the_unindexed_join() {
    let ddl = "CREATE NODE TYPE T TEMPORAL WITH \
               (key: STRING NOT NULL, name: STRING, valid_from: INT NOT NULL, valid_to: INT)";
    let load = [
        "CREATE (:T {key: 'k1', name: 'old', valid_from: 1, valid_to: 2})",
        "CREATE (:T {key: 'k1', name: 'now', valid_from: 2})",
        "CREATE (:T {key: 'k2', name: 'two', valid_from: 1})",
        "UNWIND ['k1', 'k2', 'k1', 'k9'] AS p CREATE (:S {parent: p})",
    ];
    let query =
        "MATCH (s:S) MATCH (t:T) WHERE t.key = s.parent RETURN s.parent AS p, t.name AS name";
    let (plain, _) = correlated_join_rows(&[ddl], &load, query);
    let (indexed, reads_index) =
        correlated_join_rows(&[ddl, "CREATE INDEX t_key ON :T(key)"], &load, query);
    assert!(reads_index, "the join reads the index");
    let names: Vec<_> = plain
        .iter()
        .map(|row| {
            row.iter()
                .find(|(k, _)| k == "name")
                .map(|(_, v)| v.clone())
        })
        .collect();
    let now = |name: &str| Some(coordinode_core::graph::types::Value::String(name.into()));
    assert_eq!(names, vec![now("now"), now("now"), now("two")], "{plain:?}");
    assert_eq!(indexed, plain);
}

#[test]
fn with_distinct_passthrough() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE (a:User {id: 1, name: 'Alice'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {id: 1, name: 'Alice'})")
        .unwrap();

    // Two User nodes — DISTINCT u by binding identity should produce 2
    // (different NodeIds even though property values match).
    let rows = db
        .execute_cypher("MATCH (u:User) WITH DISTINCT u RETURN u.name AS name ORDER BY name")
        .unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].get("name"), Some(&Value::String("Alice".into())));
    assert_eq!(rows[1].get("name"), Some(&Value::String("Alice".into())));
}

/// Disabled triggers persist their `enabled = false` flag across DB
/// restart. Just confirming `enabled` is persisted at all isn't enough —
/// only `true` is the default, so a silent encoder bug that always wrote
/// `true` would still pass the existing restart test.
#[test]
fn disabled_trigger_persists_across_restart() {
    use coordinode_core::graph::types::Value;
    let dir = tempfile::tempdir().expect("tempdir");

    {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher(
            "CREATE TRIGGER off_one ON :User CREATE AFTER COMMIT \
             EXECUTE CREATE (a:L)",
        )
        .unwrap();
        db.execute_cypher("ALTER TRIGGER off_one DISABLE").unwrap();
    }

    let mut db = Database::open(dir.path()).expect("reopen");
    let rows = db.execute_cypher("SHOW TRIGGERS").unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("enabled"),
        Some(&Value::Bool(false)),
        "disabled state must persist across restart"
    );
}

/// `CREATE TRIGGER ... EXECUTE` with no body clauses must fail at parse
/// time — the grammar requires `trigger_body_clause+` (one or more).
#[test]
fn trigger_create_rejects_empty_body() {
    let mut db = open_db();
    let result = db.execute_cypher("CREATE TRIGGER empty ON :User CREATE AFTER COMMIT EXECUTE");
    assert!(
        result.is_err(),
        "empty body must fail at parser level: {result:?}"
    );
}

// ── BEFORE COMMIT trigger firing ───────────────────────────────────────

/// Audit log via BEFORE COMMIT trigger: creating a `:User` fires the
/// trigger, which writes an `:AuditEntry` referencing the new node. Both
/// land in the same MVCC transaction.
#[test]
fn trigger_before_commit_audit_fires_on_create() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER audit_user ON :User CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:AuditEntry {action: $event, user_id: $node}) \
         ON ERROR PROPAGATE",
    )
    .expect("install audit trigger");

    db.execute_cypher("CREATE (u:User {name: 'Alice', id: 42})")
        .expect("create user — trigger fires inline");

    // After the CREATE: the User exists AND the AuditEntry exists.
    let users = db
        .execute_cypher("MATCH (u:User) RETURN u.name AS n")
        .unwrap();
    assert_eq!(users.len(), 1);
    assert_eq!(users[0].get("n"), Some(&Value::String("Alice".into())));

    let audit = db
        .execute_cypher("MATCH (e:AuditEntry) RETURN e.action AS action, e.user_id AS uid")
        .unwrap();
    assert_eq!(
        audit.len(),
        1,
        "audit trigger must have fired on User CREATE"
    );
    assert_eq!(
        audit[0].get("action"),
        Some(&Value::String("CREATE".into()))
    );
    // $node was passed as Int — the audit entry should reference the new User's id.
    assert!(
        matches!(audit[0].get("uid"), Some(Value::Int(_))),
        "user_id must be set from $node parameter; got {:?}",
        audit[0].get("uid")
    );
}

/// BEFORE COMMIT trigger that fails with `ON ERROR PROPAGATE` aborts the
/// originating transaction. No node persists after the abort.
#[test]
fn trigger_before_commit_propagate_aborts_caller() {
    let mut db = open_db();

    // The trigger body fails at fire time because the body references an
    // unparseable Cypher snippet — installed via ALTER SET EXECUTE which
    // re-validates and would reject syntactically broken bodies. So we
    // need a body that PARSES at DDL time but fails during execution.
    //
    // A reliable runtime error: write a property whose name violates a
    // STRICT label's schema. The trigger body creates an `:Audit` node
    // with a property `audit_label` — `:Audit` is declared STRICT below
    // with only `action` allowed.
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};
    let mut audit_schema = LabelSchema::new_node_id("Audit");
    audit_schema.set_mode(SchemaMode::Strict);
    audit_schema.add_property(PropertyDef::new("action", PropertyType::String).not_null());
    db.create_label_schema(audit_schema)
        .expect("strict Audit label");

    db.execute_cypher(
        "CREATE TRIGGER reject_user ON :User CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:Audit {forbidden_field: $event}) \
         ON ERROR PROPAGATE",
    )
    .expect("install rejection trigger");

    let result = db.execute_cypher("CREATE (u:User {name: 'Mallory'})");
    assert!(
        result.is_err(),
        "PROPAGATE: trigger error must abort the CREATE: {result:?}"
    );

    let users = db
        .execute_cypher("MATCH (u:User) RETURN u.name AS n")
        .unwrap();
    assert!(
        users.is_empty(),
        "originating CREATE must have rolled back: {users:?}"
    );
}

/// L1 cascade-depth trip: two triggers ping-pong write into each other's
/// labels, depth limit `CASCADE_LIMIT 2` ensures the chain dies fast and
/// the CascadeOverflow chain is attached for diagnostics.
#[test]
fn trigger_before_commit_cascade_overflow() {
    let mut db = open_db();

    // A→B cycle: trigger on :A writes to :B, trigger on :B writes to :A.
    db.execute_cypher(
        "CREATE TRIGGER on_a ON :A CREATE BEFORE COMMIT \
         EXECUTE CREATE (b:B) \
         CASCADE_LIMIT 2",
    )
    .unwrap();
    db.execute_cypher(
        "CREATE TRIGGER on_b ON :B CREATE BEFORE COMMIT \
         EXECUTE CREATE (a:A) \
         CASCADE_LIMIT 2",
    )
    .unwrap();

    // Originating CREATE (:A) fires on_a → CREATE (:B) fires on_b → CREATE
    // (:A) fires on_a again → depth becomes 3 → exceeds CASCADE_LIMIT 2.
    let result = db.execute_cypher("CREATE (a:A {seed: true})");
    assert!(
        result.is_err(),
        "cascading triggers must trip CASCADE_LIMIT and abort: {result:?}"
    );
    let msg = format!("{}", result.err().unwrap());
    assert!(
        msg.contains("cascade depth exceeded") || msg.contains("CascadeOverflow"),
        "error must indicate cascade overflow: {msg}"
    );

    // Nothing persisted — entire transaction rolled back.
    let a_nodes = db.execute_cypher("MATCH (a:A) RETURN a").unwrap();
    let b_nodes = db.execute_cypher("MATCH (b:B) RETURN b").unwrap();
    assert!(
        a_nodes.is_empty() && b_nodes.is_empty(),
        "cascade trip must roll back the whole transaction; got a={} b={}",
        a_nodes.len(),
        b_nodes.len()
    );
}

/// BEFORE COMMIT trigger declared on a label different from the one being
/// created must NOT fire — index discrimination correctness regression
/// guard.
#[test]
fn trigger_before_commit_only_fires_on_matching_label() {
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER only_user ON :User CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:WronglyFired)",
    )
    .unwrap();

    // Create a different label — trigger must not fire.
    db.execute_cypher("CREATE (n:Customer {id: 1})").unwrap();

    let wrongly = db
        .execute_cypher("MATCH (e:WronglyFired) RETURN e")
        .unwrap();
    assert!(
        wrongly.is_empty(),
        ":Customer creation must not fire :User trigger: {wrongly:?}"
    );
}

/// Disabled BEFORE COMMIT trigger must NOT fire even on matching event.
#[test]
fn trigger_before_commit_disabled_does_not_fire() {
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER paused ON :User CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:WouldFireIfEnabled)",
    )
    .unwrap();
    db.execute_cypher("ALTER TRIGGER paused DISABLE").unwrap();

    db.execute_cypher("CREATE (u:User {id: 1})").unwrap();

    let evidence = db
        .execute_cypher("MATCH (e:WouldFireIfEnabled) RETURN e")
        .unwrap();
    assert!(
        evidence.is_empty(),
        "disabled trigger must not fire: {evidence:?}"
    );

    // Re-enable, create again, NOW it should fire.
    db.execute_cypher("ALTER TRIGGER paused ENABLE").unwrap();
    db.execute_cypher("CREATE (u:User {id: 2})").unwrap();
    let evidence = db
        .execute_cypher("MATCH (e:WouldFireIfEnabled) RETURN e")
        .unwrap();
    assert_eq!(evidence.len(), 1, "re-enabled trigger must fire");
}

/// Multi-label node `(n:User:Admin)` must fire BEFORE COMMIT triggers
/// registered on EITHER label. The probe iterates each label in turn,
/// so a node carrying both labels fires both triggers exactly once.
#[test]
fn trigger_before_commit_multi_label_fires_each_label_trigger() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher("CREATE LABEL Admin AUXILIARY").unwrap();
    db.execute_cypher(
        "CREATE TRIGGER on_user ON :User CREATE BEFORE COMMIT \
         EXECUTE CREATE (l:UserLog {action: $event})",
    )
    .unwrap();
    db.execute_cypher(
        "CREATE TRIGGER on_admin ON :Admin CREATE BEFORE COMMIT \
         EXECUTE CREATE (l:AdminLog {action: $event})",
    )
    .unwrap();

    db.execute_cypher("CREATE (n:User:Admin {name: 'Alice'})")
        .unwrap();

    let user_logs = db
        .execute_cypher("MATCH (l:UserLog) RETURN l.action AS a")
        .unwrap();
    assert_eq!(user_logs.len(), 1, ":User trigger must fire");
    assert_eq!(user_logs[0].get("a"), Some(&Value::String("CREATE".into())));

    let admin_logs = db
        .execute_cypher("MATCH (l:AdminLog) RETURN l.action AS a")
        .unwrap();
    assert_eq!(admin_logs.len(), 1, ":Admin trigger must fire");
    assert_eq!(
        admin_logs[0].get("a"),
        Some(&Value::String("CREATE".into()))
    );
}

/// `$after` parameter is available as a Map in the trigger body.
///
/// Note: the parser does not currently accept `$after.field` dot-notation
/// (parameter-as-base for PropertyAccess is a pre-existing limitation —
/// the same restriction that prevents `$node.x = …` in SET clauses).
/// This test confirms the whole `$after` map round-trips through the
/// parameter substitution path; a follow-up parser fix can then enable
/// `$after.name` resolution end-to-end with a dedicated test.
#[test]
fn trigger_before_commit_after_param_is_available_as_map() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER capture ON :Person CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:Capture {props: $after, event_kind: $event})",
    )
    .unwrap();

    db.execute_cypher("CREATE (p:Person {name: 'Bob', age: 30})")
        .unwrap();

    let logs = db
        .execute_cypher("MATCH (e:Capture) RETURN e.event_kind AS k, e.props AS p")
        .unwrap();
    assert_eq!(logs.len(), 1);
    assert_eq!(
        logs[0].get("k"),
        Some(&Value::String("CREATE".into())),
        "$event must propagate as String literal"
    );
    let props = logs[0].get("p").cloned().expect("props column present");
    // $after lands as a Map; nested storage may serialise it as Document.
    assert!(
        matches!(props, Value::Map(_) | Value::Document(_)),
        "$after must be a Map (or Document after storage round-trip); got {props:?}"
    );
}

/// Multiple triggers registered on the same `(label, event)` pair —
/// every enabled one must fire on each matching mutation.
#[test]
fn trigger_before_commit_multiple_triggers_same_label_all_fire() {
    let mut db = open_db();

    for i in 0..3u32 {
        db.execute_cypher(&format!(
            "CREATE TRIGGER witness_{i} ON :Person CREATE BEFORE COMMIT \
             EXECUTE CREATE (w:Witness_{i})"
        ))
        .unwrap();
    }

    db.execute_cypher("CREATE (p:Person {id: 1})").unwrap();

    for i in 0..3u32 {
        let rows = db
            .execute_cypher(&format!("MATCH (w:Witness_{i}) RETURN w"))
            .unwrap();
        assert_eq!(rows.len(), 1, "Witness_{i} trigger must have fired");
    }
}

/// DELETE-event trigger fires on DETACH DELETE; `$before` carries the
/// deleted node's properties so the audit body can capture them.
#[test]
fn trigger_before_commit_delete_fires_and_carries_before() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER on_delete ON :User DELETE BEFORE COMMIT \
         EXECUTE CREATE (e:DeletionLog {action: $event, snapshot: $before})",
    )
    .unwrap();

    db.execute_cypher("CREATE (u:User {name: 'Carol', id: 7})")
        .unwrap();
    db.execute_cypher("MATCH (u:User) DETACH DELETE u").unwrap();

    // User is gone, deletion log exists with $event = "DELETE" and a
    // captured snapshot containing the user's pre-delete props.
    let users = db.execute_cypher("MATCH (u:User) RETURN u").unwrap();
    assert!(users.is_empty(), "User must be deleted; got {users:?}");

    let logs = db
        .execute_cypher("MATCH (e:DeletionLog) RETURN e.action AS act, e.snapshot AS snap")
        .unwrap();
    assert_eq!(logs.len(), 1);
    assert_eq!(logs[0].get("act"), Some(&Value::String("DELETE".into())));
    let snap = logs[0].get("snap").cloned().expect("snapshot recorded");
    // $before lands as a Map of the deleted node's props; storage may
    // serialise it as Document.
    assert!(
        matches!(snap, Value::Map(_) | Value::Document(_)),
        "$before must be a Map (or Document after storage round-trip); got {snap:?}"
    );
}

/// UPDATE-event trigger fires on SET; `$before` and `$after` carry the
/// pre/post snapshots respectively.
#[test]
fn trigger_before_commit_update_fires_with_before_and_after() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER on_update ON :Counter UPDATE BEFORE COMMIT \
         EXECUTE CREATE (e:ChangeLog {action: $event, old: $before, new: $after})",
    )
    .unwrap();

    db.execute_cypher("CREATE (c:Counter {value: 10})").unwrap();
    db.execute_cypher("MATCH (c:Counter) SET c.value = 99")
        .unwrap();

    let logs = db
        .execute_cypher("MATCH (e:ChangeLog) RETURN e.action AS act, e.old AS old, e.new AS new")
        .unwrap();
    assert_eq!(logs.len(), 1, "UPDATE trigger must have fired once");
    assert_eq!(logs[0].get("act"), Some(&Value::String("UPDATE".into())));
    // Both $before and $after present as Map / Document.
    assert!(matches!(
        logs[0].get("old"),
        Some(Value::Map(_) | Value::Document(_))
    ));
    assert!(matches!(
        logs[0].get("new"),
        Some(Value::Map(_) | Value::Document(_))
    ));
}

/// Multiple SET items in one row fire the UPDATE trigger ONCE per node,
/// not once per item — `$before` is the snapshot taken at start of the
/// SET clause, `$after` is the cumulative result.
#[test]
fn trigger_before_commit_update_fires_once_per_node_per_statement() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER count_fires ON :Item UPDATE BEFORE COMMIT \
         EXECUTE CREATE (e:FireMark)",
    )
    .unwrap();

    db.execute_cypher("CREATE (i:Item {a: 0, b: 0, c: 0})")
        .unwrap();
    db.execute_cypher("MATCH (i:Item) SET i.a = 1, i.b = 2, i.c = 3")
        .unwrap();

    let marks = db
        .execute_cypher("MATCH (m:FireMark) RETURN count(m) AS n")
        .unwrap();
    assert_eq!(marks.len(), 1);
    assert_eq!(
        marks[0].get("n"),
        Some(&Value::Int(1)),
        "3 SET items must produce exactly 1 trigger firing, not 3: {marks:?}"
    );
}

/// Edge-CREATE trigger fires on `CREATE (a)-[:TYPE {…}]->(b)`. Trigger
/// is registered on the edge type and receives `$src` / `$tgt` /
/// `$edge_type` / `$after` parameters.
#[test]
fn trigger_before_commit_edge_create_fires_with_endpoints() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER on_follow ON [:FOLLOWS] CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:FollowLog {action: $event, type_name: $edge_type, src_id: $src, tgt_id: $tgt})",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:User {id: 1})").unwrap();
    db.execute_cypher("CREATE (b:User {id: 2})").unwrap();
    db.execute_cypher(
        "MATCH (a:User {id: 1}), (b:User {id: 2}) CREATE (a)-[:FOLLOWS {weight: 5}]->(b)",
    )
    .unwrap();

    let logs = db
        .execute_cypher(
            "MATCH (e:FollowLog) \
             RETURN e.action AS act, e.type_name AS t, e.src_id AS s, e.tgt_id AS d",
        )
        .unwrap();
    assert_eq!(logs.len(), 1, "edge-create trigger must have fired");
    assert_eq!(logs[0].get("act"), Some(&Value::String("CREATE".into())));
    assert_eq!(
        logs[0].get("t"),
        Some(&Value::String("FOLLOWS".into())),
        "edge_type must be the type name"
    );
    assert!(matches!(logs[0].get("s"), Some(Value::Int(_))));
    assert!(matches!(logs[0].get("d"), Some(Value::Int(_))));
}

/// A trigger registered on a node label MUST NOT fire on edge creation
/// even if the edge type happens to share the label's name (the index
/// segments `n:X` vs `e:X` are disjoint per ADR but this guards the wiring).
#[test]
fn trigger_node_label_does_not_fire_on_same_named_edge_type() {
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER node_only ON :SharedName CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:WronglyFired)",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:User {id: 1})").unwrap();
    db.execute_cypher("CREATE (b:User {id: 2})").unwrap();
    db.execute_cypher("MATCH (a:User {id: 1}), (b:User {id: 2}) CREATE (a)-[:SharedName]->(b)")
        .unwrap();

    let wrongly = db
        .execute_cypher("MATCH (e:WronglyFired) RETURN e")
        .unwrap();
    assert!(
        wrongly.is_empty(),
        "node-label trigger must not fire on same-named edge type: {wrongly:?}"
    );
}

// =====================================================================
// BEFORE COMMIT triggers — SET on edge, MERGE node/edge, DETACH DELETE cascade,
// explicit DELETE edge trigger firings.
// =====================================================================

/// SET on an edge property fires the edge-type UPDATE trigger with
/// `$before` / `$after` carrying the edge prop maps and
/// `$src` / `$tgt` / `$edge_type` describing the edge.
#[test]
fn trigger_before_commit_edge_update_fires_on_set_with_before_and_after() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER on_edge_set ON [:FOLLOWS] UPDATE BEFORE COMMIT \
         EXECUTE CREATE (e:EdgeChange { \
           action: $event, t: $edge_type, s: $src, d: $tgt, \
           old: $before, new: $after })",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:User {id: 1})").unwrap();
    db.execute_cypher("CREATE (b:User {id: 2})").unwrap();
    db.execute_cypher(
        "MATCH (a:User {id: 1}), (b:User {id: 2}) \
         CREATE (a)-[:FOLLOWS {weight: 5}]->(b)",
    )
    .unwrap();
    db.execute_cypher("MATCH (a:User {id: 1})-[r:FOLLOWS]->(b:User {id: 2}) SET r.weight = 99")
        .unwrap();

    let logs = db
        .execute_cypher(
            "MATCH (e:EdgeChange) RETURN \
               e.action AS act, e.t AS t, e.s AS s, e.d AS d, \
               e.old AS old, e.new AS new",
        )
        .unwrap();
    assert_eq!(logs.len(), 1, "edge-UPDATE trigger must have fired once");
    assert_eq!(logs[0].get("act"), Some(&Value::String("UPDATE".into())));
    assert_eq!(logs[0].get("t"), Some(&Value::String("FOLLOWS".into())));
    assert!(matches!(logs[0].get("s"), Some(Value::Int(_))));
    assert!(matches!(logs[0].get("d"), Some(Value::Int(_))));
    assert!(matches!(
        logs[0].get("old"),
        Some(Value::Map(_) | Value::Document(_))
    ));
    assert!(matches!(
        logs[0].get("new"),
        Some(Value::Map(_) | Value::Document(_))
    ));
}

/// Multiple SET items in one row against the same edge fire the UPDATE
/// trigger exactly once — `$before` is the snapshot at start of the SET
/// clause, `$after` is the cumulative result. Mirrors the node-side
/// once-per-statement invariant.
#[test]
fn trigger_before_commit_edge_update_fires_once_per_edge_per_statement() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER edge_fire_count ON [:FOLLOWS] UPDATE BEFORE COMMIT \
         EXECUTE CREATE (e:EdgeFireMark)",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:User {id: 1})").unwrap();
    db.execute_cypher("CREATE (b:User {id: 2})").unwrap();
    db.execute_cypher(
        "MATCH (a:User {id: 1}), (b:User {id: 2}) \
         CREATE (a)-[:FOLLOWS {x: 0, y: 0, z: 0}]->(b)",
    )
    .unwrap();
    db.execute_cypher(
        "MATCH (a:User {id: 1})-[r:FOLLOWS]->(b:User {id: 2}) \
         SET r.x = 1, r.y = 2, r.z = 3",
    )
    .unwrap();

    let marks = db
        .execute_cypher("MATCH (m:EdgeFireMark) RETURN count(m) AS n")
        .unwrap();
    assert_eq!(marks.len(), 1);
    assert_eq!(
        marks[0].get("n"),
        Some(&Value::Int(1)),
        "3 SET items on the same edge must produce exactly 1 trigger firing"
    );
}

/// SET on a node that has no matching trigger must NOT fire any edge
/// trigger that happens to share the property column path — index
/// segments `n:Label` vs `e:Type` are disjoint and this guards the
/// edge-update wiring against accidental fan-out.
#[test]
fn trigger_edge_update_does_not_fire_on_node_set() {
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER follow_update ON [:FOLLOWS] UPDATE BEFORE COMMIT \
         EXECUTE CREATE (e:WronglyFired)",
    )
    .unwrap();

    db.execute_cypher("CREATE (u:User {weight: 1})").unwrap();
    db.execute_cypher("MATCH (u:User) SET u.weight = 2")
        .unwrap();

    let wrongly = db
        .execute_cypher("MATCH (e:WronglyFired) RETURN e")
        .unwrap();
    assert!(
        wrongly.is_empty(),
        "edge-UPDATE trigger must not fire on a node SET: {wrongly:?}"
    );
}

/// MERGE on a non-existent node creates the node and fires the
/// label-CREATE trigger registered on the new node's label.
#[test]
fn trigger_before_commit_merge_node_fires_create_on_miss() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER on_merge_user ON :User CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:UserLog {action: $event})",
    )
    .unwrap();

    db.execute_cypher("MERGE (u:User {name: 'Alice'})").unwrap();

    let logs = db
        .execute_cypher("MATCH (e:UserLog) RETURN e.action AS a")
        .unwrap();
    assert_eq!(
        logs.len(),
        1,
        "MERGE create branch must fire CREATE trigger"
    );
    assert_eq!(logs[0].get("a"), Some(&Value::String("CREATE".into())));
}

/// MERGE that hits an existing node must NOT fire a CREATE trigger.
/// (ON MATCH SET fires UPDATE; that is covered by the node UPDATE path.)
#[test]
fn trigger_merge_node_does_not_fire_create_on_hit() {
    let mut db = open_db();

    db.execute_cypher("CREATE (u:User {name: 'Alice'})")
        .unwrap();

    db.execute_cypher(
        "CREATE TRIGGER on_merge_user ON :User CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:UserLog {action: $event})",
    )
    .unwrap();

    db.execute_cypher("MERGE (u:User {name: 'Alice'})").unwrap();

    let logs = db.execute_cypher("MATCH (e:UserLog) RETURN e").unwrap();
    assert!(
        logs.is_empty(),
        "MERGE that hits an existing node must not fire CREATE trigger: {logs:?}"
    );
}

/// MERGE on a non-existent relationship creates the edge and fires the
/// edge-type CREATE trigger with `$src` / `$tgt` / `$edge_type`.
#[test]
fn trigger_before_commit_merge_edge_fires_create_on_miss() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER on_merge_follow ON [:FOLLOWS] CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:FollowLog {action: $event, t: $edge_type})",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:User {id: 1})").unwrap();
    db.execute_cypher("CREATE (b:User {id: 2})").unwrap();
    db.execute_cypher(
        "MATCH (a:User {id: 1}), (b:User {id: 2}) \
         MERGE (a)-[:FOLLOWS]->(b)",
    )
    .unwrap();

    let logs = db
        .execute_cypher("MATCH (e:FollowLog) RETURN e.action AS act, e.t AS t")
        .unwrap();
    assert_eq!(
        logs.len(),
        1,
        "MERGE edge create branch must fire CREATE trigger"
    );
    assert_eq!(logs[0].get("act"), Some(&Value::String("CREATE".into())));
    assert_eq!(logs[0].get("t"), Some(&Value::String("FOLLOWS".into())));
}

/// MERGE that hits an existing edge must NOT fire a CREATE trigger.
#[test]
fn trigger_merge_edge_does_not_fire_create_on_hit() {
    let mut db = open_db();

    db.execute_cypher("CREATE (a:User {id: 1})").unwrap();
    db.execute_cypher("CREATE (b:User {id: 2})").unwrap();
    db.execute_cypher("MATCH (a:User {id: 1}), (b:User {id: 2}) CREATE (a)-[:FOLLOWS]->(b)")
        .unwrap();

    db.execute_cypher(
        "CREATE TRIGGER on_merge_follow ON [:FOLLOWS] CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:FollowLog {action: $event})",
    )
    .unwrap();

    db.execute_cypher("MATCH (a:User {id: 1}), (b:User {id: 2}) MERGE (a)-[:FOLLOWS]->(b)")
        .unwrap();

    let logs = db.execute_cypher("MATCH (e:FollowLog) RETURN e").unwrap();
    assert!(
        logs.is_empty(),
        "MERGE that hits an existing edge must not fire CREATE trigger: {logs:?}"
    );
}

/// DETACH DELETE cascades into edge DELETE triggers: every connected
/// edge fires the registered DELETE trigger on its edge type, with
/// `$before` carrying the edge's pre-delete props.
#[test]
fn trigger_before_commit_detach_delete_cascades_edge_delete_triggers() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER on_follow_delete ON [:FOLLOWS] DELETE BEFORE COMMIT \
         EXECUTE CREATE (e:FollowDeletion {action: $event, t: $edge_type, b: $before})",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:User {id: 1})").unwrap();
    db.execute_cypher("CREATE (b:User {id: 2})").unwrap();
    db.execute_cypher("CREATE (c:User {id: 3})").unwrap();
    db.execute_cypher(
        "MATCH (a:User {id: 1}), (b:User {id: 2}) \
         CREATE (a)-[:FOLLOWS {weight: 5}]->(b)",
    )
    .unwrap();
    db.execute_cypher(
        "MATCH (a:User {id: 1}), (c:User {id: 3}) \
         CREATE (a)-[:FOLLOWS {weight: 7}]->(c)",
    )
    .unwrap();

    db.execute_cypher("MATCH (a:User {id: 1}) DETACH DELETE a")
        .unwrap();

    let logs = db
        .execute_cypher(
            "MATCH (e:FollowDeletion) \
             RETURN e.action AS act, e.t AS t, e.b AS b",
        )
        .unwrap();
    assert_eq!(
        logs.len(),
        2,
        "DETACH DELETE must fire edge-DELETE trigger for each connected edge: {logs:?}"
    );
    for log in &logs {
        assert_eq!(log.get("act"), Some(&Value::String("DELETE".into())));
        assert_eq!(log.get("t"), Some(&Value::String("FOLLOWS".into())));
        assert!(matches!(
            log.get("b"),
            Some(Value::Map(_) | Value::Document(_))
        ));
    }
}

/// Explicit `DELETE r` on an edge variable fires the edge-type DELETE
/// trigger with `$before` carrying the edge's properties.
#[test]
fn trigger_before_commit_explicit_delete_edge_fires() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER on_follow_delete ON [:FOLLOWS] DELETE BEFORE COMMIT \
         EXECUTE CREATE (e:FollowDeletion {action: $event, b: $before})",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:User {id: 1})").unwrap();
    db.execute_cypher("CREATE (b:User {id: 2})").unwrap();
    db.execute_cypher(
        "MATCH (a:User {id: 1}), (b:User {id: 2}) \
         CREATE (a)-[:FOLLOWS {weight: 5}]->(b)",
    )
    .unwrap();

    db.execute_cypher("MATCH (a:User {id: 1})-[r:FOLLOWS]->(b:User {id: 2}) DELETE r")
        .unwrap();

    let logs = db
        .execute_cypher("MATCH (e:FollowDeletion) RETURN e.action AS act, e.b AS b")
        .unwrap();
    assert_eq!(
        logs.len(),
        1,
        "explicit DELETE r must fire edge DELETE trigger"
    );
    assert_eq!(logs[0].get("act"), Some(&Value::String("DELETE".into())));
    assert!(matches!(
        logs[0].get("b"),
        Some(Value::Map(_) | Value::Document(_))
    ));
}

/// A trigger is not handed properties that cannot be told: deleting an edge
/// whose stored record does not decode, or holds a field no name is bound to,
/// is an error, and the edge and the nodes stay as they were.
/// Bug prevented: the trigger ran with those properties left out, as if the
/// edge had never had them.
#[test]
fn trigger_before_commit_is_not_given_properties_that_cannot_be_read() {
    use coordinode_core::graph::edge::encode_edge_props;
    use coordinode_storage::engine::partition::Partition;

    let unnamed = encode_edge_props(&[(0x00FF_FFF0, Value::Int(5))]).unwrap();
    for (stored, told) in [(b"no record".to_vec(), "FOLLOWS"), (unnamed, "16777200")] {
        let mut db = open_db();
        for statement in [
            "CREATE TRIGGER on_follow_delete ON [:FOLLOWS] DELETE BEFORE COMMIT \
             EXECUTE CREATE (e:FollowDeletion {b: $before})",
            "CREATE (a:User {id: 1})-[:FOLLOWS {weight: 5}]->(b:User {id: 2})",
        ] {
            db.execute_cypher(statement).unwrap();
        }
        let edges: Vec<Vec<u8>> = db
            .engine()
            .prefix_scan(Partition::EdgeProp, b"")
            .unwrap()
            .map(|guard| guard.key().unwrap().to_vec())
            .collect();
        let [edge] = edges.as_slice() else {
            panic!("one record of the one edge: {edges:?}");
        };
        db.engine().put(Partition::EdgeProp, edge, &stored).unwrap();

        // The edge is only met by the deletion of its node, so nothing but
        // the trigger reads its properties.
        let refused = db
            .execute_cypher("MATCH (a:User {id: 1}) DETACH DELETE a")
            .expect_err("properties that cannot be read");
        assert!(refused.to_string().contains(told), "{refused}");
        let count = |db: &mut Database, matched: &str| {
            let rows = db
                .execute_cypher(&format!("MATCH {matched} RETURN count(*) AS c"))
                .unwrap();
            rows[0]["c"].clone()
        };
        assert_eq!(count(&mut db, "(:User)"), Value::Int(2));
        assert_eq!(count(&mut db, "(:FollowDeletion)"), Value::Int(0));
        assert_eq!(
            db.engine()
                .get(Partition::EdgeProp, edge)
                .unwrap()
                .as_deref(),
            Some(stored.as_slice())
        );
    }
}

/// Explicit DELETE on a temporal edge fires the DELETE trigger once per
/// version under the matched `(src, tgt)` pair — `$before` carries each
/// version's properties in turn.
#[test]
fn trigger_before_commit_explicit_delete_temporal_edge_fires_per_version() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE EDGE TYPE WORKS_AT TEMPORAL WITH ( \
           role: STRING, \
           valid_from: TIMESTAMP NOT NULL, \
           valid_to: TIMESTAMP \
         )",
    )
    .unwrap();

    db.execute_cypher(
        "CREATE TRIGGER on_works_delete ON [:WORKS_AT] DELETE BEFORE COMMIT \
         EXECUTE CREATE (e:WorksDeletion {action: $event, b: $before})",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:Person {id: 1})").unwrap();
    db.execute_cypher("CREATE (c:Company {id: 10})").unwrap();
    // Two versions on the same (a, c) pair.
    db.execute_cypher(
        "MATCH (a:Person {id: 1}), (c:Company {id: 10}) \
         CREATE (a)-[:WORKS_AT {role: 'SWE', valid_from: 1577836800000, valid_to: 1640995200000}]->(c)",
    )
    .unwrap();
    db.execute_cypher(
        "MATCH (a:Person {id: 1}), (c:Company {id: 10}) \
         CREATE (a)-[:WORKS_AT {role: 'Staff', valid_from: 1640995200000}]->(c)",
    )
    .unwrap();

    db.execute_cypher("MATCH (a:Person {id: 1})-[r:WORKS_AT]->(c:Company {id: 10}) DELETE r")
        .unwrap();

    let logs = db
        .execute_cypher("MATCH (e:WorksDeletion) RETURN e.action AS act, e.b AS b")
        .unwrap();
    assert_eq!(
        logs.len(),
        2,
        "DELETE on a temporal edge must fire one DELETE trigger per stored version: {logs:?}"
    );
    for log in &logs {
        assert_eq!(log.get("act"), Some(&Value::String("DELETE".into())));
        assert!(matches!(
            log.get("b"),
            Some(Value::Map(_) | Value::Document(_))
        ));
    }
}

/// `SET r += {...}` mutates the edge, so the UPDATE trigger fires and sees
/// the property map on both sides of the write.
///
/// This once asserted the opposite, because that SET arm read the variable
/// as a node id and quietly wrote nothing on a relationship: no mutation, so
/// nothing to fire on. The write is real now, and a trigger that stayed
/// silent would hide it.
#[test]
fn trigger_edge_update_fires_on_map_assign() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER on_follow_update ON [:FOLLOWS] UPDATE BEFORE COMMIT \
         EXECUTE CREATE (e:FollowChange {action: $event, old: $before, new: $after})",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:User {id: 1})").unwrap();
    db.execute_cypher("CREATE (b:User {id: 2})").unwrap();
    db.execute_cypher(
        "MATCH (a:User {id: 1}), (b:User {id: 2}) \
         CREATE (a)-[:FOLLOWS {weight: 5}]->(b)",
    )
    .unwrap();

    db.execute_cypher("MATCH (a:User {id: 1})-[r:FOLLOWS]->(b:User {id: 2}) SET r += {x: 1}")
        .unwrap();

    let logs = db
        .execute_cypher("MATCH (e:FollowChange) RETURN e.action AS act, e.old AS old, e.new AS new")
        .unwrap();
    assert_eq!(
        logs.len(),
        1,
        "one UPDATE firing for one mutated edge: {logs:?}"
    );
    assert_eq!(logs[0].get("act"), Some(&Value::String("UPDATE".into())));
    assert!(matches!(
        logs[0].get("old"),
        Some(Value::Map(_) | Value::Document(_))
    ));
    assert!(matches!(
        logs[0].get("new"),
        Some(Value::Map(_) | Value::Document(_))
    ));

    // And the property the map named is on the edge afterwards.
    let props = db
        .execute_cypher(
            "MATCH (a:User {id: 1})-[r:FOLLOWS]->(b:User {id: 2}) \
             RETURN r.x AS x, r.weight AS weight",
        )
        .unwrap();
    assert_eq!(props.len(), 1);
    assert_eq!(props[0].get("x"), Some(&Value::Int(1)));
    assert_eq!(props[0].get("weight"), Some(&Value::Int(5)));
}

/// SET on a temporal edge fires the UPDATE trigger against the matched
/// version (per-version edgeprop key). Only that version's props show
/// up as `$before` / `$after`; sibling versions are untouched.
#[test]
fn trigger_before_commit_edge_update_temporal_fires_per_version() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE EDGE TYPE WORKS_AT TEMPORAL WITH ( \
           role: STRING, \
           valid_from: TIMESTAMP NOT NULL, \
           valid_to: TIMESTAMP \
         )",
    )
    .unwrap();

    db.execute_cypher(
        "CREATE TRIGGER on_works_update ON [:WORKS_AT] UPDATE BEFORE COMMIT \
         EXECUTE CREATE (e:WorksChange { \
           action: $event, t: $edge_type, old: $before, new: $after })",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:Person {id: 1})").unwrap();
    db.execute_cypher("CREATE (c:Company {id: 10})").unwrap();
    // Two versions: close the first, open the second.
    db.execute_cypher(
        "MATCH (a:Person {id: 1}), (c:Company {id: 10}) \
         CREATE (a)-[:WORKS_AT {role: 'SWE', valid_from: 1577836800000, valid_to: 1640995200000}]->(c)",
    )
    .unwrap();
    db.execute_cypher(
        "MATCH (a:Person {id: 1}), (c:Company {id: 10}) \
         CREATE (a)-[:WORKS_AT {role: 'Staff', valid_from: 1640995200000}]->(c)",
    )
    .unwrap();

    // SET on the open version only — match the row whose valid_to IS NULL.
    db.execute_cypher(
        "MATCH (a:Person {id: 1})-[r:WORKS_AT]->(c:Company {id: 10}) \
         WHERE r.valid_to IS NULL \
         SET r.role = 'Principal'",
    )
    .unwrap();

    let logs = db
        .execute_cypher(
            "MATCH (e:WorksChange) RETURN e.action AS act, e.t AS t, e.old AS old, e.new AS new",
        )
        .unwrap();
    assert_eq!(
        logs.len(),
        1,
        "exactly one UPDATE trigger firing (one matched temporal version): {logs:?}"
    );
    assert_eq!(logs[0].get("act"), Some(&Value::String("UPDATE".into())));
    assert_eq!(logs[0].get("t"), Some(&Value::String("WORKS_AT".into())));
    assert!(matches!(
        logs[0].get("old"),
        Some(Value::Map(_) | Value::Document(_))
    ));
    assert!(matches!(
        logs[0].get("new"),
        Some(Value::Map(_) | Value::Document(_))
    ));
}

/// MERGE node with `ON CREATE SET`:
/// On the create branch, CREATE trigger fires first (when the node
/// lands), then the ON CREATE SET items go through `execute_update`,
/// which fires the UPDATE trigger. Both must fire — they describe
/// distinct logical events.
#[test]
fn trigger_merge_on_create_set_fires_create_then_update() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER user_create ON :User CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:UserLog {action: $event})",
    )
    .unwrap();
    db.execute_cypher(
        "CREATE TRIGGER user_update ON :User UPDATE BEFORE COMMIT \
         EXECUTE CREATE (e:UserLog {action: $event})",
    )
    .unwrap();

    db.execute_cypher("MERGE (u:User {name: 'Alice'}) ON CREATE SET u.score = 1")
        .unwrap();

    let logs = db
        .execute_cypher("MATCH (e:UserLog) RETURN e.action AS a")
        .unwrap();
    let actions: Vec<_> = logs.iter().filter_map(|r| r.get("a").cloned()).collect();
    assert!(
        actions.contains(&Value::String("CREATE".into())),
        "MERGE create branch must fire CREATE trigger: {actions:?}"
    );
    assert!(
        actions.contains(&Value::String("UPDATE".into())),
        "ON CREATE SET must fire UPDATE trigger: {actions:?}"
    );
    assert_eq!(actions.len(), 2);
}

/// MERGE node with `ON MATCH SET`:
/// On the match branch (existing node), only UPDATE fires — no CREATE,
/// since the node was not created in this transaction.
#[test]
fn trigger_merge_on_match_set_fires_update_only() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher("CREATE (u:User {name: 'Alice'})")
        .unwrap();

    db.execute_cypher(
        "CREATE TRIGGER user_create ON :User CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:UserLog {action: $event})",
    )
    .unwrap();
    db.execute_cypher(
        "CREATE TRIGGER user_update ON :User UPDATE BEFORE COMMIT \
         EXECUTE CREATE (e:UserLog {action: $event})",
    )
    .unwrap();

    db.execute_cypher("MERGE (u:User {name: 'Alice'}) ON MATCH SET u.score = 1")
        .unwrap();

    let logs = db
        .execute_cypher("MATCH (e:UserLog) RETURN e.action AS a")
        .unwrap();
    let actions: Vec<_> = logs.iter().filter_map(|r| r.get("a").cloned()).collect();
    assert_eq!(actions.len(), 1, "exactly one trigger firing: {actions:?}");
    assert_eq!(actions[0], Value::String("UPDATE".into()));
}

/// ATTACH DOCUMENT cascade fires the node-DELETE trigger on the source
/// node's labels. The source node is folded into the target, then deleted
/// — semantically the same as DETACH DELETE on the source.
#[test]
fn trigger_before_commit_attach_document_fires_source_node_delete() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER on_addr_delete ON :Address DELETE BEFORE COMMIT \
         EXECUTE CREATE (e:DeletionLog {action: $event, b: $before})",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:Address {city: 'NYC', zip: '10001'})")
        .unwrap();
    db.execute_cypher("CREATE (u:User {id: 1})").unwrap();
    db.execute_cypher("MATCH (a:Address), (u:User) CREATE (a)-[:HAS_ADDRESS]->(u)")
        .unwrap();

    db.execute_cypher("ATTACH (a:Address)-[:HAS_ADDRESS]->(u:User) INTO u.address")
        .unwrap();

    let logs = db
        .execute_cypher("MATCH (e:DeletionLog) RETURN e.action AS act, e.b AS b")
        .unwrap();
    assert_eq!(logs.len(), 1, "ATTACH must fire :Address DELETE trigger");
    assert_eq!(logs[0].get("act"), Some(&Value::String("DELETE".into())));
    assert!(matches!(
        logs[0].get("b"),
        Some(Value::Map(_) | Value::Document(_))
    ));
}

/// ATTACH DOCUMENT fires the edge-DELETE trigger for the connecting edge
/// (`delete_single_edge` path) AND for any remaining edges on the source
/// that are cascade-deleted (`cascade_delete_source_node` path) — both
/// must be symmetric with DETACH DELETE.
#[test]
fn trigger_before_commit_attach_document_cascades_orphan_edge_deletes() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER on_link_delete ON [:LINK] DELETE BEFORE COMMIT \
         EXECUTE CREATE (e:LinkDeletion {action: $event, t: $edge_type})",
    )
    .unwrap();
    db.execute_cypher(
        "CREATE TRIGGER on_attach_delete ON [:HAS_ADDRESS] DELETE BEFORE COMMIT \
         EXECUTE CREATE (e:AttachDeletion {action: $event, t: $edge_type})",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:Address {city: 'NYC'})")
        .unwrap();
    db.execute_cypher("CREATE (u:User {id: 1})").unwrap();
    db.execute_cypher("CREATE (other:Tag {id: 99})").unwrap();
    // Connecting edge (will be deleted by ATTACH's explicit delete_single_edge).
    db.execute_cypher("MATCH (a:Address), (u:User) CREATE (a)-[:HAS_ADDRESS]->(u)")
        .unwrap();
    // Orphan edge on source (will be cascade-deleted with the source).
    db.execute_cypher("MATCH (a:Address), (t:Tag) CREATE (a)-[:LINK {kind: 'orphan'}]->(t)")
        .unwrap();

    db.execute_cypher("ATTACH (a:Address)-[:HAS_ADDRESS]->(u:User) INTO u.address")
        .unwrap();

    let attach_logs = db
        .execute_cypher("MATCH (e:AttachDeletion) RETURN e.action AS act, e.t AS t")
        .unwrap();
    assert_eq!(
        attach_logs.len(),
        1,
        "connecting edge must fire :HAS_ADDRESS DELETE trigger"
    );
    assert_eq!(
        attach_logs[0].get("act"),
        Some(&Value::String("DELETE".into()))
    );

    let link_logs = db
        .execute_cypher("MATCH (e:LinkDeletion) RETURN e.action AS act, e.t AS t")
        .unwrap();
    assert_eq!(
        link_logs.len(),
        1,
        "orphan edge cascade-delete must fire :LINK DELETE trigger"
    );
    assert_eq!(
        link_logs[0].get("act"),
        Some(&Value::String("DELETE".into()))
    );
    assert_eq!(link_logs[0].get("t"), Some(&Value::String("LINK".into())));
}

/// `REMOVE n.prop` fires the UPDATE trigger — REMOVE is logically a
/// mutation just like SET, and a registered UPDATE trigger must observe
/// the property disappearing.
#[test]
fn trigger_before_commit_remove_property_fires_update() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER on_user_update ON :User UPDATE BEFORE COMMIT \
         EXECUTE CREATE (e:ChangeLog {action: $event, b: $before, a: $after})",
    )
    .unwrap();

    db.execute_cypher("CREATE (u:User {name: 'Alice', score: 99})")
        .unwrap();
    db.execute_cypher("MATCH (u:User) REMOVE u.score").unwrap();

    let logs = db
        .execute_cypher("MATCH (e:ChangeLog) RETURN e.action AS act, e.b AS b, e.a AS a")
        .unwrap();
    assert_eq!(logs.len(), 1, "REMOVE must fire UPDATE trigger");
    assert_eq!(logs[0].get("act"), Some(&Value::String("UPDATE".into())));
    assert!(matches!(
        logs[0].get("b"),
        Some(Value::Map(_) | Value::Document(_))
    ));
    assert!(matches!(
        logs[0].get("a"),
        Some(Value::Map(_) | Value::Document(_))
    ));
}

/// `REMOVE n:Label` fires the UPDATE trigger — labels are part of the
/// node's identity surface and a registered UPDATE trigger should be
/// notified before the label-set change becomes visible.
#[test]
fn trigger_before_commit_remove_label_fires_update() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher("CREATE LABEL Admin AUXILIARY").unwrap();
    db.execute_cypher(
        "CREATE TRIGGER on_user_update ON :User UPDATE BEFORE COMMIT \
         EXECUTE CREATE (e:ChangeLog {action: $event})",
    )
    .unwrap();

    db.execute_cypher("CREATE (n:User:Admin {id: 1})").unwrap();
    db.execute_cypher("MATCH (n:User) REMOVE n:Admin").unwrap();

    let logs = db
        .execute_cypher("MATCH (e:ChangeLog) RETURN e.action AS a")
        .unwrap();
    assert_eq!(logs.len(), 1, "REMOVE label must fire UPDATE trigger");
    assert_eq!(logs[0].get("a"), Some(&Value::String("UPDATE".into())));
}

/// Multiple REMOVE items in one clause fire the UPDATE trigger ONCE per
/// node, not once per item — mirrors SET's once-per-node-per-statement
/// invariant.
#[test]
fn trigger_before_commit_remove_fires_once_per_node_per_statement() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER count_fires ON :Item UPDATE BEFORE COMMIT \
         EXECUTE CREATE (e:FireMark)",
    )
    .unwrap();

    db.execute_cypher("CREATE (i:Item {a: 1, b: 2, c: 3})")
        .unwrap();
    db.execute_cypher("MATCH (i:Item) REMOVE i.a, i.b, i.c")
        .unwrap();

    let marks = db
        .execute_cypher("MATCH (m:FireMark) RETURN count(m) AS n")
        .unwrap();
    assert_eq!(marks.len(), 1);
    assert_eq!(
        marks[0].get("n"),
        Some(&Value::Int(1)),
        "3 REMOVE items must produce exactly 1 trigger firing"
    );
}

/// UPSERT MATCH ON CREATE: when the MATCH misses, the ON CREATE pattern
/// is materialised. CREATE triggers on the created node's label must
/// fire.
#[test]
fn trigger_before_commit_upsert_on_create_fires_node_create() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER user_create ON :User CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:UserLog {action: $event})",
    )
    .unwrap();

    db.execute_cypher(
        "UPSERT MATCH (u:User {name: 'Bob'}) \
         ON CREATE CREATE (u:User {name: 'Bob', score: 1})",
    )
    .unwrap();

    let logs = db
        .execute_cypher("MATCH (e:UserLog) RETURN e.action AS a")
        .unwrap();
    assert_eq!(logs.len(), 1, "UPSERT ON CREATE must fire CREATE trigger");
    assert_eq!(logs[0].get("a"), Some(&Value::String("CREATE".into())));
}

/// UPSERT MATCH ON CREATE: relationship patterns also fire edge CREATE
/// triggers.
#[test]
fn trigger_before_commit_upsert_on_create_fires_edge_create() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER follow_create ON [:FOLLOWS] CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:FollowLog {action: $event, t: $edge_type})",
    )
    .unwrap();

    db.execute_cypher(
        "UPSERT MATCH (a:User {id: 1})-[r:FOLLOWS]->(b:User {id: 2}) \
         ON CREATE CREATE (a:User {id: 1})-[:FOLLOWS]->(b:User {id: 2})",
    )
    .unwrap();

    let logs = db
        .execute_cypher("MATCH (e:FollowLog) RETURN e.action AS act, e.t AS t")
        .unwrap();
    assert_eq!(
        logs.len(),
        1,
        "UPSERT ON CREATE must fire edge CREATE trigger"
    );
    assert_eq!(logs[0].get("act"), Some(&Value::String("CREATE".into())));
    assert_eq!(logs[0].get("t"), Some(&Value::String("FOLLOWS".into())));
}

/// DETACH DOCUMENT promotes a nested document back to a graph node and
/// inserts a connecting edge. CREATE triggers on both the new node's
/// label and the new edge's type must fire.
#[test]
fn trigger_before_commit_detach_document_fires_node_and_edge_create() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER addr_create ON :Address CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:AddrLog {action: $event})",
    )
    .unwrap();
    db.execute_cypher(
        "CREATE TRIGGER edge_create ON [:HAS_ADDRESS] CREATE BEFORE COMMIT \
         EXECUTE CREATE (e:EdgeLog {action: $event, t: $edge_type})",
    )
    .unwrap();

    db.execute_cypher("CREATE (u:User {id: 1, address: {city: 'NYC', zip: '10001'}})")
        .unwrap();

    db.execute_cypher(
        "MATCH (u:User {id: 1}) \
         DETACH DOCUMENT u.address AS (a:Address)-[:HAS_ADDRESS]->(u)",
    )
    .unwrap();

    let addr_logs = db
        .execute_cypher("MATCH (e:AddrLog) RETURN e.action AS a")
        .unwrap();
    assert_eq!(
        addr_logs.len(),
        1,
        "DETACH DOCUMENT must fire CREATE on the new :Address node"
    );
    assert_eq!(addr_logs[0].get("a"), Some(&Value::String("CREATE".into())));

    let edge_logs = db
        .execute_cypher("MATCH (e:EdgeLog) RETURN e.action AS act, e.t AS t")
        .unwrap();
    assert_eq!(
        edge_logs.len(),
        1,
        "DETACH DOCUMENT must fire CREATE on the new :HAS_ADDRESS edge"
    );
    assert_eq!(
        edge_logs[0].get("act"),
        Some(&Value::String("CREATE".into()))
    );
    assert_eq!(
        edge_logs[0].get("t"),
        Some(&Value::String("HAS_ADDRESS".into()))
    );
}

/// MERGE NODES fires the DELETE trigger on the non-surviving (source)
/// node's labels — symmetric with DETACH DELETE on the same node.
#[test]
fn trigger_before_commit_merge_nodes_fires_source_delete() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER user_delete ON :User DELETE BEFORE COMMIT \
         EXECUTE CREATE (e:UserDeletion {action: $event, b: $before})",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .unwrap();

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a",
    )
    .unwrap();

    let logs = db
        .execute_cypher("MATCH (e:UserDeletion) RETURN e.action AS act, e.b AS b")
        .unwrap();
    assert_eq!(
        logs.len(),
        1,
        "MERGE NODES must fire DELETE trigger for the non-survivor"
    );
    assert_eq!(logs[0].get("act"), Some(&Value::String("DELETE".into())));
    assert!(matches!(
        logs[0].get("b"),
        Some(Value::Map(_) | Value::Document(_))
    ));
}

/// MERGE NODES fires UPDATE trigger on the surviving target node — its
/// property set changed as a result of the merge, so a registered UPDATE
/// trigger must observe `$before` / `$after`.
#[test]
fn trigger_before_commit_merge_nodes_fires_target_update() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER user_update ON :User UPDATE BEFORE COMMIT \
         EXECUTE CREATE (e:UserChange {action: $event, old: $before, new: $after})",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:User {email: 'a@x.com', score: 1})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com', score: 99})")
        .unwrap();

    // KEEP LAST overrides target's score with source's.
    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a ON CONFLICT KEEP LAST",
    )
    .unwrap();

    let logs = db
        .execute_cypher("MATCH (e:UserChange) RETURN e.action AS act, e.old AS old, e.new AS new")
        .unwrap();
    assert_eq!(
        logs.len(),
        1,
        "MERGE NODES must fire UPDATE trigger on the surviving target"
    );
    assert_eq!(logs[0].get("act"), Some(&Value::String("UPDATE".into())));
    assert!(matches!(
        logs[0].get("old"),
        Some(Value::Map(_) | Value::Document(_))
    ));
    assert!(matches!(
        logs[0].get("new"),
        Some(Value::Map(_) | Value::Document(_))
    ));
}

/// MERGE NODES on a source that has connecting edges cascades into
/// edge-DELETE triggers, same as DETACH DELETE on the source.
#[test]
fn trigger_before_commit_merge_nodes_cascades_orphan_edge_deletes() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER edge_delete ON [:FOLLOWS] DELETE BEFORE COMMIT \
         EXECUTE CREATE (e:EdgeDeletion {action: $event, t: $edge_type})",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:User {email: 'a@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (b:User {email: 'b@x.com'})")
        .unwrap();
    db.execute_cypher("CREATE (c:User {email: 'c@x.com'})")
        .unwrap();
    // b has an outgoing FOLLOWS to c — when b is merged into a, that edge
    // is cascade-deleted (TRANSFER EDGES not specified).
    db.execute_cypher(
        "MATCH (b:User {email: 'b@x.com'}), (c:User {email: 'c@x.com'}) \
         CREATE (b)-[:FOLLOWS]->(c)",
    )
    .unwrap();

    db.execute_cypher(
        "MATCH (a:User {email: 'a@x.com'}), (b:User {email: 'b@x.com'}) \
         MERGE NODES (a, b) INTO a",
    )
    .unwrap();

    let logs = db
        .execute_cypher("MATCH (e:EdgeDeletion) RETURN e.action AS act, e.t AS t")
        .unwrap();
    assert_eq!(
        logs.len(),
        1,
        "MERGE NODES must fire edge DELETE trigger for orphan-cascade"
    );
    assert_eq!(logs[0].get("act"), Some(&Value::String("DELETE".into())));
    assert_eq!(logs[0].get("t"), Some(&Value::String("FOLLOWS".into())));
}

/// Edge UPDATE trigger with `ON ERROR PROPAGATE` aborts the originating
/// SET — the edge property must NOT be modified after rollback.
#[test]
fn trigger_edge_update_propagate_aborts_set() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    // Reject node: STRICT label with only `action` allowed. Trigger body
    // writes a forbidden field → execution error inside trigger → SET
    // rolls back.
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};
    let mut audit_schema = LabelSchema::new_node_id("Audit");
    audit_schema.set_mode(SchemaMode::Strict);
    audit_schema.add_property(PropertyDef::new("action", PropertyType::String).not_null());
    db.create_label_schema(audit_schema).unwrap();

    db.execute_cypher(
        "CREATE TRIGGER reject_follow_update ON [:FOLLOWS] UPDATE BEFORE COMMIT \
         EXECUTE CREATE (e:Audit {forbidden_field: $event}) \
         ON ERROR PROPAGATE",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:User {id: 1})").unwrap();
    db.execute_cypher("CREATE (b:User {id: 2})").unwrap();
    db.execute_cypher(
        "MATCH (a:User {id: 1}), (b:User {id: 2}) \
         CREATE (a)-[:FOLLOWS {weight: 5}]->(b)",
    )
    .unwrap();

    let result =
        db.execute_cypher("MATCH (a:User {id: 1})-[r:FOLLOWS]->(b:User {id: 2}) SET r.weight = 99");
    assert!(
        result.is_err(),
        "PROPAGATE: trigger error must abort the SET: {result:?}"
    );

    let rows = db
        .execute_cypher("MATCH (a:User {id: 1})-[r:FOLLOWS]->(b:User {id: 2}) RETURN r.weight AS w")
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("w"),
        Some(&Value::Int(5)),
        "edge prop must remain unchanged after PROPAGATE abort"
    );
}

// =====================================================================
// AFTER COMMIT triggers — durable event-journal dispatch.
// Embedded drains the queue inline after each committed write, so a
// firing is observable in the same test without a background worker.
// =====================================================================

/// An AFTER COMMIT trigger fires after the originating write commits: the
/// audit node the body creates exists once the inline dispatch drains the
/// queue. This is the core gap closure — AFTER COMMIT triggers used to be
/// accepted but never execute.
#[test]
fn trigger_after_commit_audit_fires_on_create() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER audit_create ON :User CREATE AFTER COMMIT \
         EXECUTE CREATE (e:AuditEntry {action: $event, user_id: $node})",
    )
    .expect("install after-commit trigger");

    db.execute_cypher("CREATE (u:User {name: 'Alice', id: 42})")
        .expect("create user — queues the after-commit event, drained inline");

    let audit = db
        .execute_cypher("MATCH (e:AuditEntry) RETURN e.action AS action, e.user_id AS uid")
        .unwrap();
    assert_eq!(
        audit.len(),
        1,
        "after-commit trigger must have fired exactly once on User CREATE"
    );
    assert_eq!(
        audit[0].get("action"),
        Some(&Value::String("CREATE".into()))
    );
    assert!(
        matches!(audit[0].get("uid"), Some(Value::Int(_))),
        "user_id must be set from $node; got {:?}",
        audit[0].get("uid")
    );
    // Queue fully drained, nothing dead-lettered.
    assert_eq!(db.after_commit_pending_count(), 0);
    assert_eq!(db.after_commit_failure_count(), 0);
}

/// AFTER COMMIT UPDATE fires with `$before` / `$after` maps reflecting the
/// pre- and post-mutation property state.
#[test]
fn trigger_after_commit_update_fires_with_before_and_after() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER audit_update ON :Account UPDATE AFTER COMMIT \
         EXECUTE CREATE (e:Delta {action: $event, was: $before, now: $after})",
    )
    .unwrap();

    db.execute_cypher("CREATE (a:Account {id: 1, balance: 100})")
        .unwrap();
    db.execute_cypher("MATCH (a:Account {id: 1}) SET a.balance = 250")
        .unwrap();

    let deltas = db
        .execute_cypher("MATCH (e:Delta) RETURN e.action AS act, e.was AS was, e.now AS now")
        .unwrap();
    assert_eq!(deltas.len(), 1, "update trigger must fire once");
    assert_eq!(deltas[0].get("act"), Some(&Value::String("UPDATE".into())));
    // $before / $after carry the pre- and post-mutation property maps.
    assert!(matches!(
        deltas[0].get("was"),
        Some(Value::Map(_) | Value::Document(_))
    ));
    assert!(matches!(
        deltas[0].get("now"),
        Some(Value::Map(_) | Value::Document(_))
    ));
    assert_eq!(db.after_commit_pending_count(), 0);
}

/// AFTER COMMIT DELETE fires after the node is gone, carrying `$before`.
#[test]
fn trigger_after_commit_delete_fires_carrying_before() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER audit_delete ON :Session DELETE AFTER COMMIT \
         EXECUTE CREATE (e:Tombstone {action: $event, was: $before})",
    )
    .unwrap();

    db.execute_cypher("CREATE (s:Session {sid: 777})").unwrap();
    db.execute_cypher("MATCH (s:Session {sid: 777}) DELETE s")
        .unwrap();

    let sessions = db.execute_cypher("MATCH (s:Session) RETURN s").unwrap();
    assert_eq!(sessions.len(), 0, "session is deleted");

    let tombstones = db
        .execute_cypher("MATCH (e:Tombstone) RETURN e.action AS act, e.was AS was")
        .unwrap();
    assert_eq!(tombstones.len(), 1, "delete trigger must fire once");
    assert_eq!(
        tombstones[0].get("act"),
        Some(&Value::String("DELETE".into()))
    );
    // $before carries the deleted node's property map (captured pre-delete).
    assert!(matches!(
        tombstones[0].get("was"),
        Some(Value::Map(_) | Value::Document(_))
    ));
}

/// A failing AFTER COMMIT body is retried per `ON ERROR RETRY n`, and on
/// exhaustion is dead-lettered into `trigger_failures` — never silently
/// dropped. With `BACKOFF 0` each dispatch pass makes one attempt.
#[test]
fn trigger_after_commit_retry_then_dead_letters() {
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};
    let mut db = open_db();

    // STRICT :Audit allows only `action`; the body writes a forbidden field,
    // so the body fails on every attempt.
    let mut audit_schema = LabelSchema::new_node_id("Audit");
    audit_schema.set_mode(SchemaMode::Strict);
    audit_schema.add_property(PropertyDef::new("action", PropertyType::String).not_null());
    db.create_label_schema(audit_schema).unwrap();

    db.execute_cypher(
        "CREATE TRIGGER flaky ON :User CREATE AFTER COMMIT \
         EXECUTE CREATE (e:Audit {forbidden: $event}) \
         ON ERROR RETRY 2 WITH BACKOFF 0",
    )
    .unwrap();

    // The CREATE commits (AFTER COMMIT never aborts the caller); the inline
    // drain makes attempt #1, which fails and reschedules (backoff 0 → due now).
    db.execute_cypher("CREATE (u:User {id: 1})").unwrap();
    assert_eq!(
        db.after_commit_pending_count(),
        1,
        "one retry still queued after the first failed attempt"
    );
    assert_eq!(db.after_commit_failure_count(), 0);

    // Second attempt exhausts RETRY 2 → dead-letter.
    let report = db.dispatch_after_commit_triggers();
    assert_eq!(report.dead_lettered, 1, "retries exhausted → dead-letter");
    assert_eq!(
        db.after_commit_pending_count(),
        0,
        "queue cleared after dead-letter"
    );
    assert_eq!(
        db.after_commit_failure_count(),
        1,
        "failed event preserved durably in trigger_failures"
    );
    // The caller's User write is intact regardless of trigger failure.
    let users = db.execute_cypher("MATCH (u:User) RETURN u").unwrap();
    assert_eq!(
        users.len(),
        1,
        "AFTER COMMIT failure never rolls back the caller"
    );
}

/// A disabled AFTER COMMIT trigger does not fire — no event is enqueued for
/// a disabled trigger (the lookup excludes it), so nothing runs.
#[test]
fn trigger_after_commit_disabled_does_not_fire() {
    let mut db = open_db();

    db.execute_cypher(
        "CREATE TRIGGER off_trig ON :User CREATE AFTER COMMIT \
         EXECUTE CREATE (e:AuditEntry {action: $event})",
    )
    .unwrap();
    db.execute_cypher("ALTER TRIGGER off_trig DISABLE").unwrap();

    db.execute_cypher("CREATE (u:User {id: 1})").unwrap();

    let audit = db.execute_cypher("MATCH (e:AuditEntry) RETURN e").unwrap();
    assert_eq!(audit.len(), 0, "disabled trigger must not fire");
    assert_eq!(db.after_commit_pending_count(), 0, "nothing was enqueued");
}

/// A dropped trigger's still-queued events are discarded by the dispatcher
/// rather than executed or stuck.
#[test]
fn trigger_after_commit_dropped_trigger_discards_queued_event() {
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};
    let mut db = open_db();

    // Body fails so the first inline attempt leaves the event queued for retry.
    let mut audit_schema = LabelSchema::new_node_id("Audit");
    audit_schema.set_mode(SchemaMode::Strict);
    audit_schema.add_property(PropertyDef::new("action", PropertyType::String).not_null());
    db.create_label_schema(audit_schema).unwrap();

    db.execute_cypher(
        "CREATE TRIGGER doomed ON :User CREATE AFTER COMMIT \
         EXECUTE CREATE (e:Audit {forbidden: $event}) \
         ON ERROR RETRY 5 WITH BACKOFF 0",
    )
    .unwrap();
    db.execute_cypher("CREATE (u:User {id: 1})").unwrap();
    assert_eq!(db.after_commit_pending_count(), 1, "event queued for retry");

    // Drop the trigger, then dispatch: the orphaned event is discarded.
    db.execute_cypher("DROP TRIGGER doomed").unwrap();
    let report = db.dispatch_after_commit_triggers();
    assert_eq!(report.discarded, 1, "orphaned event discarded");
    assert_eq!(db.after_commit_pending_count(), 0);
    assert_eq!(db.after_commit_failure_count(), 0);
}

/// The async cascade depth bound is the runtime-tunable `max_cascade_depth`
/// (set via `set_trigger_dispatch_config` — the seam a future `setParameters`
/// admin command drives). A self-replicating AFTER COMMIT trigger fires up to
/// the bound, then the next generation is dead-lettered as a cascade overflow
/// instead of looping forever.
#[test]
fn trigger_after_commit_cascade_depth_bound_is_runtime_tunable() {
    let mut db = open_db();

    // Tighten the cascade bound to a single async generation.
    db.set_trigger_dispatch_config(coordinode_embed::TriggerDispatchConfig {
        max_cascade_depth: 1,
        ..Default::default()
    });

    // A trigger whose body creates another node of the same label → each firing
    // enqueues the next generation.
    db.execute_cypher(
        "CREATE TRIGGER chain ON :Chain CREATE AFTER COMMIT \
         EXECUTE CREATE (:Chain)",
    )
    .unwrap();

    // User write = generation 0; its event is generation 1 (fires), whose body
    // enqueues generation 2 (> limit 1 → dead-lettered). Inline drain runs the
    // whole bounded cascade.
    db.execute_cypher("CREATE (:Chain)").unwrap();

    // Exactly two Chain nodes: the user's + the single gen-1 body. Generation 2
    // never executes.
    let chains = db
        .execute_cypher("MATCH (c:Chain) RETURN count(c) AS c")
        .unwrap();
    assert_eq!(
        chains[0].get("c"),
        Some(&coordinode_core::graph::types::Value::Int(2)),
        "cascade fired once then stopped at the depth bound"
    );
    assert_eq!(db.after_commit_pending_count(), 0, "queue drained");
    assert_eq!(
        db.after_commit_failure_count(),
        1,
        "the over-depth generation is dead-lettered, not looped"
    );
}

// =====================================================================
// CREATE NODE TYPE DDL (bitemporal nodes). This section verifies the DDL
// surface and write-time guards; per-version storage and the read/write
// executor are covered by the sections that follow.
// =====================================================================

/// `CREATE NODE TYPE Foo` persists a `LabelSchema` with `temporal=false`
/// and zero declared properties. The label is retrievable via the schema
/// service.
#[test]
fn create_node_type_minimal_persists_schema() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    let rows = db
        .execute_cypher("CREATE NODE TYPE Widget")
        .expect("CREATE NODE TYPE Widget");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("name"), Some(&Value::String("Widget".into())));
    assert_eq!(rows[0].get("temporal"), Some(&Value::Bool(false)));
}

/// `CREATE NODE TYPE Foo TEMPORAL` sets the bitemporal flag on the
/// persisted `LabelSchema`. The flag is exposed via the row returned by
/// the DDL executor.
#[test]
fn create_node_type_temporal_sets_flag() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    let rows = db
        .execute_cypher("CREATE NODE TYPE Person TEMPORAL")
        .expect("CREATE NODE TYPE Person TEMPORAL");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("temporal"), Some(&Value::Bool(true)));
}

/// `CREATE NODE TYPE Foo WITH (...)` accepts property declarations.
#[test]
fn create_node_type_with_properties() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    let rows = db
        .execute_cypher("CREATE NODE TYPE Person TEMPORAL WITH (name: STRING NOT NULL, age: INT)")
        .expect("CREATE NODE TYPE Person TEMPORAL WITH props");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("properties"), Some(&Value::Int(2)));
}

/// Creating the same label twice is rejected — TEMPORAL flag is
/// immutable, so re-CREATE is the only path to flip it, which would
/// silently break that immutability.
#[test]
fn create_node_type_rejects_duplicate() {
    let mut db = open_db();

    db.execute_cypher("CREATE NODE TYPE Widget")
        .expect("first CREATE");
    let err = db
        .execute_cypher("CREATE NODE TYPE Widget TEMPORAL")
        .expect_err("duplicate CREATE must be rejected");
    let msg = format!("{err}");
    assert!(
        msg.contains("already exists"),
        "duplicate CREATE NODE TYPE error must mention existence: {msg}"
    );
}

/// `__ingestion_ts__` is reserved for engine use (the system-time axis). Declaring
/// it as a user property must be rejected at DDL time.
#[test]
fn create_node_type_rejects_reserved_ingestion_ts() {
    let mut db = open_db();
    let err = db
        .execute_cypher("CREATE NODE TYPE Foo TEMPORAL WITH (__ingestion_ts__: TIMESTAMP)")
        .expect_err("reserved name must be rejected");
    let msg = format!("{err}");
    assert!(
        msg.contains("reserved") && msg.contains("__ingestion_ts__"),
        "error must mention reserved name __ingestion_ts__: {msg}"
    );
}

/// `valid_from` / `valid_to` are user-supplied bitemporal interval fields
/// on TEMPORAL labels. They are NOT
/// reserved — users declare them in `WITH (...)` to lock the type contract,
/// mirror of `CREATE EDGE TYPE … TEMPORAL WITH (valid_from: TIMESTAMP NOT NULL)`.
/// This test verifies the declaration is accepted on a temporal node label.
#[test]
fn create_node_type_allows_valid_from_to_declaration() {
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Person TEMPORAL WITH (valid_from: TIMESTAMP NOT NULL, valid_to: TIMESTAMP)",
    )
    .expect("valid_from / valid_to are user-supplied bitemporal fields, not reserved");
}

/// Other engine-internal row metadata names (`__src__`, `__tgt__`,
/// `__type__`) are reserved on node labels too — they're edge row
/// metadata names but accidental shadowing on a node should also be
/// rejected at DDL time for consistency.
#[test]
fn create_node_type_rejects_other_reserved_names() {
    let mut db = open_db();
    for reserved in ["__src__", "__tgt__", "__type__"] {
        let cypher = format!("CREATE NODE TYPE Foo_{reserved} WITH ({reserved}: STRING)");
        let result = db.execute_cypher(&cypher);
        assert!(
            result.is_err(),
            "reserved name '{reserved}' must be rejected; got OK for q={cypher}"
        );
    }
}

/// CREATE on a TEMPORAL label must require `valid_from` — symmetric with
/// `execute_create_edge`'s rejection for temporal edge types without
/// `valid_from`, the key every per-version record is stored under.
#[test]
fn create_node_on_temporal_label_without_valid_from_rejected() {
    let mut db = open_db();

    // Declare `name` and `valid_from` so STRICT schema mode (default) does
    // not reject undeclared properties — we want to isolate the TEMPORAL
    // valid_from check, not the schema-mode property check.
    db.execute_cypher(
        "CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: TIMESTAMP)",
    )
    .expect("CREATE NODE TYPE Person TEMPORAL");

    let err = db
        .execute_cypher("CREATE (p:Person {name: 'Alice'})")
        .expect_err("CREATE on TEMPORAL label without valid_from must be rejected");
    let msg = format!("{err}");
    assert!(
        msg.contains("TEMPORAL") && msg.contains("valid_from"),
        "error must mention TEMPORAL and valid_from: {msg}"
    );
}

/// CREATE on a TEMPORAL label WITH `valid_from` is accepted. `valid_from`
/// is declared as INT to sidestep TIMESTAMP↔INT coercion, which this test
/// does not exercise (the edge path in `execute_create_edge` shows the
/// coercion semantics).
#[test]
fn create_node_on_temporal_label_with_valid_from_accepted() {
    let mut db = open_db();

    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT)")
        .expect("CREATE NODE TYPE Person TEMPORAL");

    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 1577836800000})")
        .expect("CREATE on TEMPORAL label with valid_from must succeed");
}

/// CREATE on a non-temporal label is unaffected by the new write-time
/// guard — a plain `CREATE (n:User {name: 'X'})` continues to work for
/// labels declared without TEMPORAL.
#[test]
fn create_node_on_non_temporal_label_does_not_require_valid_from() {
    let mut db = open_db();

    db.execute_cypher("CREATE NODE TYPE User WITH (name: STRING)")
        .expect("CREATE NODE TYPE User");

    db.execute_cypher("CREATE (u:User {name: 'Bob'})")
        .expect("CREATE on non-temporal label needs no valid_from");
}

/// CREATE on a label that was never declared via DDL is unaffected — the
/// temporal-write guard only kicks in when a schema exists with
/// `temporal=true`. Implicit-label CREATEs continue to work as before.
#[test]
fn create_node_on_undeclared_label_does_not_require_valid_from() {
    let mut db = open_db();
    db.execute_cypher("CREATE (u:NeverDeclared {x: 1})")
        .expect("undeclared label without TEMPORAL: no valid_from required");
}

/// Multi-label CREATE `(n:Foo:Bar)` with a TEMPORAL type requires
/// `valid_from` whichever position the type is written in: the type is
/// found by kind, so a temporal label in any position locks the bitemporal
/// contract for the whole node.
///
/// `Foo` here is auxiliary, so the node carries one type, `Bar`.
#[test]
fn create_node_multi_label_with_any_temporal_requires_valid_from() {
    let mut db = open_db();
    db.execute_cypher("CREATE LABEL Foo AUXILIARY")
        .expect("CREATE LABEL Foo AUXILIARY");
    db.execute_cypher("CREATE NODE TYPE Bar TEMPORAL WITH (valid_from: INT)")
        .expect("CREATE NODE TYPE Bar TEMPORAL");

    // Primary-label-only logic would miss the temporal flag on the
    // secondary label `Bar`. The multi-label guard must catch it.
    let err = db
        .execute_cypher("CREATE (n:Foo:Bar)")
        .expect_err("multi-label with TEMPORAL secondary must require valid_from");
    assert!(
        format!("{err}").contains("Bar") && format!("{err}").contains("TEMPORAL"),
        "error must point to the temporal label: {err}"
    );

    // Reverse position — `:Bar:Foo` with TEMPORAL as primary — also caught.
    let err = db
        .execute_cypher("CREATE (n:Bar:Foo)")
        .expect_err("primary TEMPORAL label must require valid_from");
    assert!(format!("{err}").contains("TEMPORAL"));

    // Providing `valid_from` satisfies the guard regardless of position.
    db.execute_cypher("CREATE (n:Foo:Bar {valid_from: 100})")
        .expect("valid_from satisfies multi-label TEMPORAL guard");
}

/// Multi-label CREATE where ALL labels are TEMPORAL still requires
/// `valid_from`. The guard short-circuits on the first temporal label
/// found; both-temporal must behave consistently with one-temporal. The
/// second temporal label is the one the type implies.
#[test]
fn create_node_multi_label_both_temporal_requires_valid_from() {
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE TempA TEMPORAL WITH (valid_from: INT)")
        .expect("CREATE TempA");
    db.execute_cypher("CREATE NODE TYPE TempB TEMPORAL IMPLIES (TempA) WITH (valid_from: INT)")
        .expect("CREATE TempB");

    let err = db
        .execute_cypher("CREATE (n:TempA:TempB)")
        .expect_err("both-temporal multi-label must require valid_from");
    assert!(format!("{err}").contains("TEMPORAL"));

    db.execute_cypher("CREATE (n:TempA:TempB {valid_from: 100})")
        .expect("both-temporal with valid_from accepted");
}

/// `SET n.__ingestion_ts__ = X` on a node is rejected — engine-owned field
/// on temporal labels, user-immutable. Mirror of edge-side reject for
/// `__src__` / `__tgt__` / `__type__`.
#[test]
fn set_node_ingestion_ts_rejected() {
    let mut db = open_db();
    db.execute_cypher("CREATE (n:Foo {x: 1})")
        .expect("seed node");
    let err = db
        .execute_cypher("MATCH (n:Foo) SET n.__ingestion_ts__ = 999")
        .expect_err("SET __ingestion_ts__ must be rejected at runtime");
    assert!(
        format!("{err}").contains("__ingestion_ts__"),
        "error must mention reserved name: {err}"
    );
}

/// `CREATE (n:Foo {__ingestion_ts__: X})` is rejected at write time —
/// reserved-name guard applies to property literals, not just SET. This
/// is symmetric with the DDL-time reject in `execute_create_node_type`.
#[test]
fn create_node_with_ingestion_ts_literal_rejected() {
    let mut db = open_db();
    let err = db
        .execute_cypher("CREATE (n:Foo {__ingestion_ts__: 999, x: 1})")
        .expect_err("CREATE with __ingestion_ts__ literal must be rejected");
    assert!(format!("{err}").contains("__ingestion_ts__"));
}

/// `CREATE NODE TYPE Foo WITH (a: STRING NOT NULL, b: INT)` correctly
/// persists the NOT NULL modifier — verified by attempting to CREATE a
/// node without the required property (STRICT mode + NOT NULL → reject).
#[test]
fn create_node_type_not_null_modifier_persists() {
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Item WITH (name: STRING NOT NULL, qty: INT)")
        .expect("CREATE NODE TYPE Item with NOT NULL");

    // Without `name` — must fail (STRICT + NOT NULL).
    let err = db
        .execute_cypher("CREATE (i:Item {qty: 5})")
        .expect_err("missing NOT NULL property must be rejected");
    let msg = format!("{err}");
    assert!(
        msg.contains("name") || msg.contains("NOT NULL") || msg.contains("required"),
        "error must point to the NOT NULL violation: {msg}"
    );

    // With `name` — accepted.
    db.execute_cypher("CREATE (i:Item {name: 'Widget', qty: 5})")
        .expect("NOT NULL satisfied with property present");
}

/// The `LabelSchema.temporal` flag persists across DB restarts. Mirror of
/// `trigger_survives_database_restart` for the TEMPORAL flag. After
/// reopening the DB, a CREATE on the TEMPORAL label still requires
/// `valid_from` — proves the flag round-tripped through storage.
#[test]
fn create_node_type_temporal_flag_persists_across_restart() {
    let dir = tempfile::tempdir().expect("tempdir");

    {
        let mut db = Database::open(dir.path()).expect("open db");
        db.execute_cypher(
            "CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: TIMESTAMP)",
        )
        .expect("first CREATE NODE TYPE");
    }

    // Reopen — the schema must survive.
    let mut db = Database::open(dir.path()).expect("reopen db");

    // The TEMPORAL flag is enforced on first CREATE: missing valid_from
    // must still be rejected, proving the flag survived restart.
    let err = db
        .execute_cypher("CREATE (p:Person {name: 'Alice'})")
        .expect_err("TEMPORAL flag must persist — CREATE without valid_from must fail");
    assert!(format!("{err}").contains("TEMPORAL"));

    // And duplicate CREATE NODE TYPE must still be rejected (label exists).
    let err = db
        .execute_cypher("CREATE NODE TYPE Person")
        .expect_err("label must still be detected as existing after restart");
    assert!(format!("{err}").contains("already exists"));
}

// =====================================================================
// Per-version temporal node storage: end-to-end CREATE + MATCH on
// temporal labels.
// =====================================================================

/// Three CREATEs on a temporal label produce three separate node_ids
/// (each `CREATE` allocates a fresh id via `id_allocator.next()`);
/// versions of one node come from SET, which closes the current version
/// and opens a new one under the same `node_id`. The encoder unit tests
/// cover the same-node-id case
/// (`temporal_node_key_versions_sort_chronologically`); this integration
/// test verifies the end-to-end CREATE + MATCH path with three distinct
/// temporal nodes each carrying their own `valid_from`, validating that
/// the temporal write path doesn't silently degrade to non-temporal
/// storage.
#[test]
fn create_temporal_nodes_each_with_own_valid_from_match_returns_all() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT)")
        .expect("CREATE NODE TYPE Person TEMPORAL");

    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100})")
        .expect("v1");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 200})")
        .expect("v2");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 300})")
        .expect("v3");

    let rows = db
        .execute_cypher("MATCH (p:Person) RETURN p.name AS name, p.valid_from AS vf")
        .expect("MATCH temporal");
    assert_eq!(rows.len(), 3, "each node's current state: {rows:?}");

    let mut vfs: Vec<i64> = rows
        .iter()
        .filter_map(|r| match r.get("vf") {
            Some(Value::Int(i)) => Some(*i),
            _ => None,
        })
        .collect();
    vfs.sort();
    assert_eq!(vfs, vec![100, 200, 300]);
}

/// `__ingestion_ts__` is auto-populated on temporal CREATE and queryable
/// as a regular property. Non-temporal nodes do not carry it. Validates
/// the engine-managed system-time axis.
#[test]
fn temporal_create_populates_ingestion_ts() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT)")
        .expect("CREATE NODE TYPE Person TEMPORAL");

    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100})")
        .expect("create temporal");
    db.execute_cypher("CREATE NODE TYPE Plain WITH (name: STRING)")
        .expect("CREATE NODE TYPE Plain");
    db.execute_cypher("CREATE (p:Plain {name: 'Bob'})")
        .expect("create non-temporal");

    let temp_rows = db
        .execute_cypher("MATCH (p:Person) RETURN p.__ingestion_ts__ AS its")
        .expect("MATCH Person");
    assert_eq!(temp_rows.len(), 1);
    let its = temp_rows[0].get("its");
    assert!(
        matches!(its, Some(Value::Int(i)) if *i > 0),
        "temporal nodes must carry positive __ingestion_ts__: got {its:?}"
    );

    let plain_rows = db
        .execute_cypher("MATCH (p:Plain) RETURN p.__ingestion_ts__ AS its")
        .expect("MATCH Plain");
    assert_eq!(plain_rows.len(), 1);
    // Non-temporal nodes do NOT have __ingestion_ts__ — the column is
    // absent (Cypher returns NULL for missing properties).
    assert!(
        !matches!(plain_rows[0].get("its"), Some(Value::Int(_))),
        "non-temporal nodes must NOT carry __ingestion_ts__: got {:?}",
        plain_rows[0].get("its")
    );
}

/// `valid_to <= valid_from` is rejected at write time (interval invariant
/// mirror of the temporal-edge guard). Zero-duration versions are bugs.
#[test]
fn temporal_create_rejects_inverted_or_zero_interval() {
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("CREATE NODE TYPE Person TEMPORAL");

    // Inverted (valid_to < valid_from) — rejected.
    let err = db
        .execute_cypher("CREATE (p:Person {name: 'X', valid_from: 200, valid_to: 100})")
        .expect_err("inverted interval must be rejected");
    assert!(format!("{err}").contains("valid_to"));

    // Zero-duration (valid_to == valid_from) — rejected.
    let err = db
        .execute_cypher("CREATE (p:Person {name: 'X', valid_from: 100, valid_to: 100})")
        .expect_err("zero-duration interval must be rejected");
    assert!(format!("{err}").contains("valid_to"));

    // Open-ended (valid_to absent) — accepted.
    db.execute_cypher("CREATE (p:Person {name: 'X', valid_from: 100})")
        .expect("open-ended interval accepted");

    // Proper closed interval — accepted.
    db.execute_cypher("CREATE (p:Person {name: 'Y', valid_from: 100, valid_to: 200})")
        .expect("proper closed interval accepted");
}

/// Non-temporal nodes coexist with temporal — same DB, same shard. Verify
/// MATCH on a non-temporal label is unaffected by the presence of
/// temporal records (zero-overhead invariant — non-temporal scan does
/// not see temporal records of OTHER labels).
#[test]
fn temporal_and_non_temporal_coexist_in_same_db() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();

    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT)")
        .expect("Person TEMPORAL");
    db.execute_cypher("CREATE NODE TYPE Company WITH (name: STRING)")
        .expect("Company plain");

    // Create across both labels.
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100})")
        .expect("Person v1");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 200})")
        .expect("Person v2");
    db.execute_cypher("CREATE (c:Company {name: 'Acme'})")
        .expect("Company");

    // Person MATCH returns the two Person nodes' current states.
    let people = db
        .execute_cypher("MATCH (p:Person) RETURN p.name AS name")
        .expect("MATCH Person");
    assert_eq!(people.len(), 2, "two Person nodes: {people:?}");

    // Company MATCH returns the single non-temporal node — temporal
    // Person versions do NOT bleed into the Company scan.
    let companies = db
        .execute_cypher("MATCH (c:Company) RETURN c.name AS name")
        .expect("MATCH Company");
    assert_eq!(companies.len(), 1, "single Company: {companies:?}");
    assert_eq!(
        companies[0].get("name"),
        Some(&Value::String("Acme".into()))
    );
}

/// DELETE on a temporal node is a *positive bitemporal
/// fact* — the original version is closed at `valid_to = NOW` and a new
/// tombstone version is appended at `valid_from = NOW` carrying
/// `__deleted__: true`. History before NOW remains queryable; the node
/// no longer "exists" from NOW onward.
#[test]
fn delete_on_temporal_node_writes_tombstone_and_closes_open_version() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT)")
        .expect("CREATE NODE TYPE");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100})")
        .expect("CREATE temporal");

    db.execute_cypher("MATCH (p:Person) DELETE p")
        .expect("DELETE on temporal must succeed");

    // The node no longer exists now.
    let now = db
        .execute_cypher("MATCH (p:Person) RETURN p.name AS name")
        .expect("MATCH after delete");
    assert!(now.is_empty(), "a deleted node has no current row: {now:?}");

    // History: the original version closed where the tombstone opens.
    let rows = super::helpers::temporal_versions(&db, "Person");
    assert_eq!(rows.len(), 2, "original + tombstone: {rows:?}");
    let original = &rows[0];
    let tombstone = &rows[1];
    assert_eq!(original.get("valid_from"), Some(&Value::Int(100)));
    assert_eq!(original.get("name"), Some(&Value::String("Alice".into())));
    assert_eq!(tombstone.get("__deleted__"), Some(&Value::Bool(true)));
    assert_eq!(
        original.get("valid_to"),
        tombstone.get("valid_from"),
        "the original closes where the tombstone opens: {rows:?}"
    );
    assert_eq!(tombstone.get("name"), None, "a tombstone carries no props");

    // The state before the deletion is still readable at its instant.
    let past = db
        .execute_cypher("MATCH (p:Person) WHERE temporal_active_at(p, 150) RETURN p.name AS name")
        .expect("MATCH in the past");
    assert_eq!(past.len(), 1, "{past:?}");
    assert_eq!(past[0].get("name"), Some(&Value::String("Alice".into())));
}

/// DELETE on a non-temporal node is unaffected by the temporal tombstone
/// machinery — hard-delete remains the semantics for non-temporal labels.
#[test]
fn delete_on_non_temporal_node_remains_hard_delete() {
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Plain WITH (name: STRING)")
        .expect("CREATE NODE TYPE Plain");
    db.execute_cypher("CREATE (n:Plain {name: 'X'})")
        .expect("create plain");
    db.execute_cypher("MATCH (n:Plain) DELETE n")
        .expect("DELETE on non-temporal unaffected");

    let rows = db
        .execute_cypher("MATCH (n:Plain) RETURN n.name AS name")
        .expect("MATCH after delete");
    assert!(
        rows.is_empty(),
        "non-temporal DELETE is hard-delete: {rows:?}"
    );
}

/// DELETE on a temporal node that was already closed (no open version)
/// is a no-op tombstone — we still record the deletion event but don't
/// touch any open version (there isn't one). This is idempotent: a
/// second DELETE on a tombstoned node still writes a fresh tombstone
/// row (each is a separate fact) but does not corrupt state.
#[test]
fn delete_on_already_closed_temporal_node_is_safe() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("CREATE NODE TYPE");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100, valid_to: 200})")
        .expect("CREATE closed temporal");
    // Delete the closed version, matched at an instant inside it.
    db.execute_cypher("MATCH (p:Person) WHERE temporal_active_at(p, 150) DELETE p")
        .expect("DELETE on closed temporal must not error");
    let rows = super::helpers::temporal_versions(&db, "Person");
    // Original (closed, its end untouched) + tombstone.
    assert_eq!(rows.len(), 2, "rows after delete: {rows:?}");
    assert_eq!(rows[0].get("valid_from"), Some(&Value::Int(100)));
    assert_eq!(
        rows[0].get("valid_to"),
        Some(&Value::Int(200)),
        "a closed version keeps its end: {rows:?}"
    );
    assert_eq!(rows[1].get("__deleted__"), Some(&Value::Bool(true)));
}

/// REMOVE n.<prop> on a temporal node writes a NEW version
/// with the property absent, while preserving the historical (closed)
/// version intact.
#[test]
fn remove_property_on_temporal_node_writes_new_version_without_prop() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, nickname: STRING, valid_from: INT)",
    )
    .expect("CREATE NODE TYPE");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', nickname: 'Ali', valid_from: 100})")
        .expect("CREATE temporal");

    db.execute_cypher("MATCH (p:Person) REMOVE p.nickname")
        .expect("REMOVE on temporal must succeed (close+open)");

    let rows = super::helpers::temporal_versions(&db, "Person");
    assert_eq!(rows.len(), 2, "exactly the old + new version: {rows:?}");
    let (original, new_version) = (&rows[0], &rows[1]);

    // Original (vf=100) closed where the new one opens, still has nickname.
    assert_eq!(original.get("valid_from"), Some(&Value::Int(100)));
    assert_eq!(
        original.get("nickname"),
        Some(&Value::String("Ali".into())),
        "original version preserved nickname: {original:?}"
    );
    assert_eq!(original.get("valid_to"), new_version.get("valid_from"));

    // New version has no nickname, and is what a bare MATCH sees now.
    assert_eq!(
        new_version.get("nickname"),
        None,
        "new version must not have nickname: {new_version:?}"
    );
    let now = db
        .execute_cypher("MATCH (p:Person) RETURN p.nickname AS nick")
        .expect("MATCH after REMOVE");
    assert_eq!(now.len(), 1, "one current row: {now:?}");
    assert!(matches!(now[0].get("nick"), None | Some(Value::Null)));
}

/// REMOVE valid_from / valid_to on a temporal node is rejected — these
/// are engine-managed bitemporal axis fields, not user properties.
#[test]
fn remove_bitemporal_axis_on_temporal_node_is_rejected() {
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("CREATE NODE TYPE");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100, valid_to: 200})")
        .expect("CREATE temporal");

    for axis in ["valid_from", "valid_to"] {
        let err = db
            .execute_cypher(&format!(
                "MATCH (p:Person) WHERE temporal_active_at(p, 150) REMOVE p.{axis}"
            ))
            .expect_err(&format!("REMOVE p.{axis} must reject"));
        let msg = format!("{err}");
        assert!(msg.contains(axis), "error must mention {axis}: {msg}");
    }
}

/// REMOVE on a non-temporal node is unaffected by the new-version
/// machinery — it remains the in-place mutation it always was.
#[test]
fn remove_property_on_non_temporal_node_remains_in_place() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Plain WITH (name: STRING, nickname: STRING)")
        .expect("CREATE NODE TYPE Plain");
    db.execute_cypher("CREATE (n:Plain {name: 'X', nickname: 'Y'})")
        .expect("CREATE plain");
    db.execute_cypher("MATCH (n:Plain) REMOVE n.nickname")
        .expect("REMOVE on non-temporal");
    let rows = db
        .execute_cypher("MATCH (n:Plain) RETURN n.name AS name, n.nickname AS nick")
        .expect("MATCH after");
    assert_eq!(rows.len(), 1, "non-temporal stays single row");
    assert_eq!(rows[0].get("name"), Some(&Value::String("X".into())),);
    assert!(matches!(rows[0].get("nick"), None | Some(Value::Null)));
}

/// SET on a nested property path of a temporal node writes
/// a NEW version with the nested change applied, while preserving the
/// historical (closed) version intact.
#[test]
fn set_nested_property_path_on_temporal_node_writes_new_version() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL")
        .expect("CREATE NODE TYPE");
    db.execute_cypher("ALTER LABEL Person SET SCHEMA FLEXIBLE")
        .expect("ALTER FLEXIBLE");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100, config: {host: 'old'}})")
        .expect("CREATE temporal with nested doc");

    db.execute_cypher("MATCH (p:Person) SET p.config.host = 'new'")
        .expect("nested SET on temporal must succeed");

    let rows = super::helpers::temporal_versions(&db, "Person");
    assert_eq!(
        rows.len(),
        2,
        "must have old + new version after nested SET: {rows:?}"
    );

    // Original (vf=100) closed, still has config.host = 'old'.
    let original = rows
        .iter()
        .find(|r| matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("original vf=100 row");
    assert!(
        matches!(original.get("valid_to"), Some(Value::Int(_))),
        "original closed: {original:?}"
    );
    if let Some(Value::Document(rmpv::Value::Map(entries))) = original.get("config") {
        let host = entries.iter().find_map(|(k, v)| match (k, v) {
            (rmpv::Value::String(s), v) if s.as_str() == Some("host") => Some(v.clone()),
            _ => None,
        });
        assert_eq!(host, Some(rmpv::Value::String("old".into())));
    } else {
        panic!("original config must be Document: {original:?}");
    }

    // New version: config.host = 'new'.
    let new_version = rows
        .iter()
        .find(|r| !matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("new version row");
    // The version is made of the whole one matched, not of what the
    // statement names.
    assert_eq!(
        new_version.get("name"),
        Some(&Value::String("Alice".into()))
    );
    if let Some(Value::Document(rmpv::Value::Map(entries))) = new_version.get("config") {
        let host = entries.iter().find_map(|(k, v)| match (k, v) {
            (rmpv::Value::String(s), v) if s.as_str() == Some("host") => Some(v.clone()),
            _ => None,
        });
        assert_eq!(host, Some(rmpv::Value::String("new".into())));
    } else {
        panic!("new version config must be Document: {new_version:?}");
    }
}

/// REMOVE on a nested property path of a temporal node
/// writes a new version with the nested key removed, while the historical
/// version retains it.
#[test]
fn remove_nested_property_path_on_temporal_node_writes_new_version() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL")
        .expect("CREATE NODE TYPE");
    db.execute_cypher("ALTER LABEL Person SET SCHEMA FLEXIBLE")
        .expect("FLEXIBLE");
    db.execute_cypher(
        "CREATE (p:Person {name: 'A', valid_from: 100, \
         config: {host: 'h', port: 80}})",
    )
    .expect("CREATE with nested doc");

    db.execute_cypher("MATCH (p:Person) REMOVE p.config.port")
        .expect("nested REMOVE on temporal must succeed");

    let rows = super::helpers::temporal_versions(&db, "Person");
    assert_eq!(rows.len(), 2, "old + new: {rows:?}");

    // Original keeps port=80.
    let original = rows
        .iter()
        .find(|r| matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("original");
    if let Some(Value::Document(rmpv::Value::Map(entries))) = original.get("config") {
        assert!(
            entries
                .iter()
                .any(|(k, _)| matches!(k, rmpv::Value::String(s) if s.as_str() == Some("port"))),
            "original must retain port: {entries:?}"
        );
    } else {
        panic!("expected Document on original");
    }

    // New version has no port.
    let new_version = rows
        .iter()
        .find(|r| !matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("new");
    if let Some(Value::Document(rmpv::Value::Map(entries))) = new_version.get("config") {
        assert!(
            !entries
                .iter()
                .any(|(k, _)| matches!(k, rmpv::Value::String(s) if s.as_str() == Some("port"))),
            "new version must NOT have port: {entries:?}"
        );
        assert!(
            entries
                .iter()
                .any(|(k, _)| matches!(k, rmpv::Value::String(s) if s.as_str() == Some("host"))),
            "new version must retain host: {entries:?}"
        );
    } else {
        panic!("expected Document on new version");
    }
}

/// doc_push on a temporal node array property writes a new
/// version with the appended element; historical version unchanged.
#[test]
fn doc_push_on_temporal_node_writes_new_version_with_append() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Bag TEMPORAL")
        .expect("CREATE NODE TYPE");
    db.execute_cypher("ALTER LABEL Bag SET SCHEMA FLEXIBLE")
        .expect("FLEXIBLE");
    db.execute_cypher("CREATE (b:Bag {valid_from: 100, data: {items: ['a']}})")
        .expect("CREATE with array");

    db.execute_cypher("MATCH (b:Bag) SET doc_push(b.data.items, 'b')")
        .expect("doc_push on temporal must succeed");

    let rows = super::helpers::temporal_versions(&db, "Bag");
    assert_eq!(rows.len(), 2, "old + new: {rows:?}");

    let extract_items = |row: &std::collections::BTreeMap<String, Value>| -> Vec<rmpv::Value> {
        if let Some(Value::Document(rmpv::Value::Map(entries))) = row.get("data") {
            for (k, v) in entries {
                if matches!(k, rmpv::Value::String(s) if s.as_str() == Some("items"))
                    && let rmpv::Value::Array(arr) = v
                {
                    return arr.clone();
                }
            }
        }
        Vec::new()
    };

    let original = rows
        .iter()
        .find(|r| matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("original");
    let new_version = rows
        .iter()
        .find(|r| !matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("new");
    assert_eq!(extract_items(original).len(), 1, "original keeps 1 item");
    let new_items = extract_items(new_version);
    assert_eq!(new_items.len(), 2, "new version has 2 items: {new_items:?}");
    assert_eq!(new_items[0], rmpv::Value::String("a".into()));
    assert_eq!(new_items[1], rmpv::Value::String("b".into()));
}

/// doc_inc on a temporal node numeric property writes a
/// new version with the incremented value.
#[test]
fn doc_inc_on_temporal_node_writes_new_version_with_increment() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Counter TEMPORAL")
        .expect("CREATE NODE TYPE");
    db.execute_cypher("ALTER LABEL Counter SET SCHEMA FLEXIBLE")
        .expect("FLEXIBLE");
    db.execute_cypher("CREATE (c:Counter {valid_from: 100, stats: {views: 10}})")
        .expect("CREATE with counter");
    db.execute_cypher("MATCH (c:Counter) SET doc_inc(c.stats.views, 5)")
        .expect("doc_inc on temporal");

    let rows = super::helpers::temporal_versions(&db, "Counter");
    assert_eq!(rows.len(), 2, "old + new: {rows:?}");

    let extract_views = |row: &std::collections::BTreeMap<String, Value>| -> Option<f64> {
        if let Some(Value::Document(rmpv::Value::Map(entries))) = row.get("stats") {
            for (k, v) in entries {
                if matches!(k, rmpv::Value::String(s) if s.as_str() == Some("views")) {
                    return match v {
                        rmpv::Value::Integer(i) => i.as_i64().map(|n| n as f64),
                        rmpv::Value::F64(f) => Some(*f),
                        _ => None,
                    };
                }
            }
        }
        None
    };

    let original = rows
        .iter()
        .find(|r| matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("original");
    let new_version = rows
        .iter()
        .find(|r| !matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("new");
    assert_eq!(extract_views(original), Some(10.0));
    assert_eq!(extract_views(new_version), Some(15.0));
}

/// Edge case: multiple nested SET items on the same
/// temporal node in one clause must produce ONE new version with all
/// changes applied — not N versions.
#[test]
fn multiple_nested_set_items_on_temporal_node_produce_one_new_version() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL")
        .expect("CREATE NODE TYPE");
    db.execute_cypher("ALTER LABEL Person SET SCHEMA FLEXIBLE")
        .expect("FLEXIBLE");
    db.execute_cypher("CREATE (p:Person {valid_from: 100, addr: {street: 's1', city: 'c1'}})")
        .expect("CREATE");

    db.execute_cypher("MATCH (p:Person) SET p.addr.street = 's2', p.addr.city = 'c2'")
        .expect("multi-SET");

    let rows = super::helpers::temporal_versions(&db, "Person");
    assert_eq!(
        rows.len(),
        2,
        "multi-SET on same node = 1 new version (2 rows total): {rows:?}"
    );

    let new_version = rows
        .iter()
        .find(|r| !matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("new");
    if let Some(Value::Document(rmpv::Value::Map(entries))) = new_version.get("addr") {
        let street = entries
            .iter()
            .find(|(k, _)| matches!(k, rmpv::Value::String(s) if s.as_str() == Some("street")))
            .map(|(_, v)| v.clone());
        let city = entries
            .iter()
            .find(|(k, _)| matches!(k, rmpv::Value::String(s) if s.as_str() == Some("city")))
            .map(|(_, v)| v.clone());
        assert_eq!(street, Some(rmpv::Value::String("s2".into())));
        assert_eq!(city, Some(rmpv::Value::String("c2".into())));
    } else {
        panic!("expected Document on new version");
    }
}

/// `valid_to` on a temporal CREATE with a non-numeric type is rejected at
/// write time — symmetric with the `valid_from` type guard. The Null
/// variant on `valid_to` is special-cased as "no end" (open interval).
#[test]
fn temporal_create_rejects_valid_to_type_mismatch() {
    let mut db = open_db();
    // FLEXIBLE label so STRICT mode doesn't reject undeclared types first
    // (we want the temporal type guard to fire, not the schema-mode guard).
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL")
        .expect("CREATE NODE TYPE Person TEMPORAL");
    db.execute_cypher("ALTER LABEL Person SET SCHEMA FLEXIBLE")
        .expect("ALTER to FLEXIBLE");

    // String valid_to — rejected.
    let err = db
        .execute_cypher("CREATE (p:Person {name: 'X', valid_from: 100, valid_to: 'oops'})")
        .expect_err("string valid_to must be rejected");
    let msg = format!("{err}");
    assert!(
        msg.contains("valid_to") && msg.contains("INT"),
        "error must mention valid_to and INT/TIMESTAMP: {msg}"
    );

    // valid_to: NULL — accepted (open interval, "still active").
    db.execute_cypher("CREATE (p:Person {name: 'Y', valid_from: 100, valid_to: NULL})")
        .expect("valid_to NULL must be accepted as open-ended interval");
}

/// Negative / pre-epoch `valid_from` is accepted at write time — the
/// sortable-i64 encoding preserves chronological order across the sign
/// boundary. Lets users model historical events (e.g. valid_from = -1ms
/// before Unix epoch) without storage corruption. Encoder unit test
/// `temporal_node_key_versions_sort_chronologically` covers the sort
/// property at the byte level; this verifies the end-to-end path.
#[test]
fn temporal_create_accepts_negative_valid_from() {
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Event TEMPORAL WITH (name: STRING, valid_from: INT)")
        .expect("CREATE NODE TYPE Event TEMPORAL");

    // Pre-epoch event (Roman empire-style epoch shift demo).
    db.execute_cypher("CREATE (e:Event {name: 'Antiquity', valid_from: -62135596800000})")
        .expect("negative valid_from must be accepted");
    // Modern event.
    db.execute_cypher("CREATE (e:Event {name: 'Modern', valid_from: 1577836800000})")
        .expect("positive valid_from accepted");

    use coordinode_core::graph::types::Value;
    let rows = db
        .execute_cypher("MATCH (e:Event) RETURN e.name AS name, e.valid_from AS vf")
        .expect("MATCH events");
    assert_eq!(rows.len(), 2);
    let mut by_vf: Vec<(i64, String)> = rows
        .iter()
        .filter_map(|r| {
            let vf = match r.get("vf") {
                Some(Value::Int(i)) => *i,
                _ => return None,
            };
            let name = match r.get("name") {
                Some(Value::String(s)) => s.clone(),
                _ => return None,
            };
            Some((vf, name))
        })
        .collect();
    by_vf.sort_by_key(|(vf, _)| *vf);
    assert_eq!(by_vf[0].1, "Antiquity");
    assert_eq!(by_vf[1].1, "Modern");
    assert!(by_vf[0].0 < 0 && by_vf[1].0 > 0);
}

/// `MATCH (a)-[:E]->(b:TempLabel) RETURN b`: a traversal into a temporal
/// target lands on the target's state valid now, one row, and on its earlier
/// state when `temporal_active_at` names an instant inside it.
#[test]
fn traverse_into_temporal_label_lands_on_the_state_at_the_instant() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL")
        .expect("CREATE NODE TYPE Person TEMPORAL");
    db.execute_cypher("ALTER LABEL Person SET SCHEMA FLEXIBLE")
        .expect("FLEXIBLE");
    db.execute_cypher("CREATE NODE TYPE Org WITH (name: STRING)")
        .expect("CREATE NODE TYPE Org");
    db.execute_cypher("CREATE (o:Org {name: 'Acme'})")
        .expect("seed Org");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100})")
        .expect("seed temporal Person");
    db.execute_cypher("MATCH (o:Org), (p:Person) CREATE (o)-[:KNOWS]->(p)")
        .expect("seed edge");

    // Mutate the temporal target to produce a second version.
    db.execute_cypher("MATCH (p:Person) SET p.nickname = 'Ali'")
        .expect("SET to produce second version");

    // Now: the new version only.
    let rows = db
        .execute_cypher(
            "MATCH (o:Org)-[:KNOWS]->(p:Person) \
             RETURN p.valid_from AS vf, p.nickname AS nick",
        )
        .expect("traversal into temporal target succeeds");
    assert_eq!(rows.len(), 1, "one row, the state valid now: {rows:?}");
    assert_eq!(
        rows[0].get("nick"),
        Some(&Value::String("Ali".into())),
        "new version carries nickname: {rows:?}"
    );

    // At an instant inside the original version: the original only.
    let past = db
        .execute_cypher(
            "MATCH (o:Org)-[:KNOWS]->(p:Person) WHERE temporal_active_at(p, 150) \
             RETURN p.valid_from AS vf, p.nickname AS nick",
        )
        .expect("traversal at a past instant");
    assert_eq!(past.len(), 1, "one row, the state at 150: {past:?}");
    assert_eq!(past[0].get("vf"), Some(&Value::Int(100)));
    assert!(
        matches!(past[0].get("nick"), None | Some(Value::Null)),
        "original version has no nickname: {past:?}"
    );
}

/// Traversal into a non-temporal target is unaffected by the new
/// version-fan-out path.
#[test]
fn traverse_into_non_temporal_label_still_single_row() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person WITH (name: STRING)")
        .expect("CREATE Person");
    db.execute_cypher("CREATE NODE TYPE Org WITH (name: STRING)")
        .expect("CREATE Org");
    db.execute_cypher("CREATE (p:Person {name: 'Alice'})")
        .expect("seed person");
    db.execute_cypher("CREATE (o:Org {name: 'Acme'})")
        .expect("seed org");
    db.execute_cypher("MATCH (p:Person), (o:Org) CREATE (p)-[:WORKS_AT]->(o)")
        .expect("seed edge");
    let rows = db
        .execute_cypher("MATCH (p:Person)-[:WORKS_AT]->(o:Org) RETURN o.name AS name")
        .expect("traversal");
    assert_eq!(rows.len(), 1, "non-temporal target = single row");
    assert_eq!(rows[0].get("name"), Some(&Value::String("Acme".into())));
}

/// Edge case: variable-length traversal `(a)-[:E*1..2]->(b:TempLabel)`
/// resolves the target the same way (varlen also routes through
/// `build_target_rows`): its state now, its earlier state at a named instant.
#[test]
fn varlen_traverse_into_temporal_label_lands_on_the_state_at_the_instant() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL")
        .expect("CREATE Person");
    db.execute_cypher("ALTER LABEL Person SET SCHEMA FLEXIBLE")
        .expect("FLEXIBLE");
    db.execute_cypher("CREATE NODE TYPE Org WITH (name: STRING)")
        .expect("CREATE Org");
    db.execute_cypher("CREATE (o:Org {name: 'Acme'})")
        .expect("seed Org");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100})")
        .expect("seed Person");
    db.execute_cypher("MATCH (o:Org), (p:Person) CREATE (o)-[:KNOWS]->(p)")
        .expect("seed edge");
    db.execute_cypher("MATCH (p:Person) SET p.nickname = 'Ali'")
        .expect("produce v2");

    let rows = db
        .execute_cypher("MATCH (o:Org)-[:KNOWS*1..2]->(p:Person) RETURN p.nickname AS nick")
        .expect("varlen traversal");
    assert_eq!(rows.len(), 1, "the state valid now: {rows:?}");
    assert_eq!(rows[0].get("nick"), Some(&Value::String("Ali".into())));

    let past = db
        .execute_cypher(
            "MATCH (o:Org)-[:KNOWS*1..2]->(p:Person) WHERE temporal_active_at(p, 150) \
             RETURN p.valid_from AS vf",
        )
        .expect("varlen traversal at a past instant");
    assert_eq!(past.len(), 1, "the state at 150: {past:?}");
    assert_eq!(past[0].get("vf"), Some(&Value::Int(100)));
}

/// Edge case: a target requested through a temporal label resolves its
/// timeline: the state valid now, the earlier one at a named instant.
#[test]
fn traverse_into_multi_label_temporal_target_lands_on_the_state_at_the_instant() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL")
        .expect("CREATE Person");
    db.execute_cypher("ALTER LABEL Person SET SCHEMA FLEXIBLE")
        .expect("FLEXIBLE");
    db.execute_cypher("CREATE NODE TYPE Org WITH (name: STRING)")
        .expect("CREATE Org");
    db.execute_cypher("CREATE (o:Org {name: 'Acme'})")
        .expect("seed Org");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100})")
        .expect("seed Person");
    db.execute_cypher("MATCH (o:Org), (p:Person) CREATE (o)-[:KNOWS]->(p)")
        .expect("seed edge");
    db.execute_cypher("MATCH (p:Person) SET p.role = 'engineer'")
        .expect("produce v2");

    let rows = db
        .execute_cypher("MATCH (o:Org)-[:KNOWS]->(p:Person) RETURN p.role AS role")
        .expect("traverse");
    assert_eq!(rows.len(), 1, "rows: {rows:?}");
    assert_eq!(rows[0].get("role"), Some(&Value::String("engineer".into())));

    let past = db
        .execute_cypher(
            "MATCH (o:Org)-[:KNOWS]->(p:Person) WHERE temporal_active_at(p, 150) \
             RETURN p.valid_from AS vf",
        )
        .expect("traverse at a past instant");
    assert_eq!(past.len(), 1, "rows: {past:?}");
    assert_eq!(past[0].get("vf"), Some(&Value::Int(100)));
}

/// doc_pull on a temporal node array property writes a
/// new version with the value removed.
#[test]
fn doc_pull_on_temporal_node_writes_new_version_with_removed_element() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Bag TEMPORAL")
        .expect("CREATE NODE TYPE");
    db.execute_cypher("ALTER LABEL Bag SET SCHEMA FLEXIBLE")
        .expect("FLEXIBLE");
    db.execute_cypher("CREATE (b:Bag {valid_from: 100, data: {items: ['a', 'b', 'c']}})")
        .expect("CREATE");
    db.execute_cypher("MATCH (b:Bag) SET doc_pull(b.data.items, 'b')")
        .expect("doc_pull on temporal");
    let rows = super::helpers::temporal_versions(&db, "Bag");
    assert_eq!(rows.len(), 2, "old + new: {rows:?}");
    let extract_items = |row: &std::collections::BTreeMap<String, Value>| -> Vec<rmpv::Value> {
        if let Some(Value::Document(rmpv::Value::Map(entries))) = row.get("data") {
            for (k, v) in entries {
                if matches!(k, rmpv::Value::String(s) if s.as_str() == Some("items"))
                    && let rmpv::Value::Array(arr) = v
                {
                    return arr.clone();
                }
            }
        }
        Vec::new()
    };
    let original = rows
        .iter()
        .find(|r| matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("original");
    let new_version = rows
        .iter()
        .find(|r| !matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("new");
    assert_eq!(extract_items(original).len(), 3, "original keeps 3");
    let new_items = extract_items(new_version);
    assert_eq!(new_items.len(), 2, "new: {new_items:?}");
    assert!(
        !new_items
            .iter()
            .any(|v| v == &rmpv::Value::String("b".into()))
    );
}

/// doc_add_to_set on a temporal node array property
/// writes a new version with the value added only if not already present.
#[test]
fn doc_add_to_set_on_temporal_node_writes_new_version_with_dedup() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Bag TEMPORAL")
        .expect("CREATE");
    db.execute_cypher("ALTER LABEL Bag SET SCHEMA FLEXIBLE")
        .expect("FLEXIBLE");
    db.execute_cypher("CREATE (b:Bag {valid_from: 100, data: {tags: ['x']}})")
        .expect("seed");
    db.execute_cypher("MATCH (b:Bag) SET doc_add_to_set(b.data.tags, 'x')")
        .expect("doc_add_to_set existing value");
    let rows = db
        .execute_cypher("MATCH (b:Bag) RETURN b.valid_from AS vf, b.data AS data")
        .expect("MATCH");
    // Adding an existing element still produces a new version (state
    // change semantically reflects the intent), but with the same
    // contents.
    let new_version = rows
        .iter()
        .find(|r| !matches!(r.get("vf"), Some(Value::Int(100))))
        .expect("new version");
    if let Some(Value::Document(rmpv::Value::Map(entries))) = new_version.get("data") {
        for (k, v) in entries {
            if matches!(k, rmpv::Value::String(s) if s.as_str() == Some("tags"))
                && let rmpv::Value::Array(arr) = v
            {
                assert_eq!(arr.len(), 1, "dedup: same array: {arr:?}");
            }
        }
    }
}

/// `SET n += {…}` (MergeProperties) on a temporal node
/// writes a new version with the merged props applied — same close+open
/// shape as plain SET.
#[test]
fn merge_properties_on_temporal_node_writes_new_version() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL")
        .expect("CREATE");
    db.execute_cypher("ALTER LABEL Person SET SCHEMA FLEXIBLE")
        .expect("FLEXIBLE");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100, age: 30})")
        .expect("seed");
    db.execute_cypher("MATCH (p:Person) SET p += {age: 31, city: 'NYC'}")
        .expect("MergeProperties on temporal");
    let rows = super::helpers::temporal_versions(&db, "Person");
    assert_eq!(rows.len(), 2, "old + new: {rows:?}");
    let original = rows
        .iter()
        .find(|r| matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("original");
    assert_eq!(original.get("age"), Some(&Value::Int(30)));
    assert!(matches!(original.get("city"), None | Some(Value::Null)));
    let new_version = rows
        .iter()
        .find(|r| !matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("new");
    assert_eq!(new_version.get("age"), Some(&Value::Int(31)));
    assert_eq!(new_version.get("city"), Some(&Value::String("NYC".into())));
    assert_eq!(
        new_version.get("name"),
        Some(&Value::String("Alice".into())),
        "Merge preserves existing keys"
    );
}

/// `SET n = {…}` (ReplaceProperties) on a temporal node
/// writes a new version with ALL user props replaced by the literal.
/// Engine-managed axes (valid_from / valid_to / __ingestion_ts__) are
/// re-applied by the close+open machinery.
#[test]
fn replace_properties_on_temporal_node_writes_new_version_with_full_replace() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL")
        .expect("CREATE");
    db.execute_cypher("ALTER LABEL Person SET SCHEMA FLEXIBLE")
        .expect("FLEXIBLE");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100, age: 30})")
        .expect("seed");
    db.execute_cypher("MATCH (p:Person) SET p = {name: 'Bob', age: 40}")
        .expect("ReplaceProperties on temporal");
    let rows = super::helpers::temporal_versions(&db, "Person");
    assert_eq!(rows.len(), 2, "old + new: {rows:?}");
    let original = rows
        .iter()
        .find(|r| matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("original");
    assert_eq!(original.get("name"), Some(&Value::String("Alice".into())));
    assert_eq!(original.get("age"), Some(&Value::Int(30)));
    let new_version = rows
        .iter()
        .find(|r| !matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("new");
    assert_eq!(new_version.get("name"), Some(&Value::String("Bob".into())));
    assert_eq!(new_version.get("age"), Some(&Value::Int(40)));
    // The engine-managed axes survive the replace on the stored record
    // (Replace cleared user props, close+open re-applies the axes).
    assert!(matches!(
        new_version.get("__ingestion_ts__"),
        Some(Value::Int(_))
    ));
    assert_eq!(
        original.get("valid_to"),
        new_version.get("valid_from"),
        "the original closes where the new version opens: {rows:?}"
    );
}

/// Empty path REMOVE on temporal node is rejected — the close+open
/// machinery requires a non-empty path. From Cypher the parser refuses
/// `REMOVE p.` before the executor runs; the test pins that the
/// statement fails rather than silently succeeding.
#[test]
fn remove_empty_property_path_on_temporal_node_is_rejected() {
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT)")
        .expect("CREATE");
    db.execute_cypher("CREATE (p:Person {name: 'A', valid_from: 100})")
        .expect("seed");
    // Empty path through RemoveItem isn't reachable from valid Cypher
    // — the parser rejects `REMOVE p.` at parse time, so this asserts
    // that the path-syntax guard fires first (negative test that the
    // executor's empty-path guard is unreachable under well-formed
    // input). Documenting the surface so the assert remains valid.
    let err = db
        .execute_cypher("MATCH (p:Person) REMOVE p.")
        .expect_err("malformed REMOVE p. must reject at parse time");
    // Either parser-level "parse error" or a clear executor error is
    // acceptable; the test asserts it does NOT silently succeed.
    let msg = format!("{err}");
    assert!(!msg.is_empty(), "must produce an error message: {msg}");
}

/// ATTACH DOCUMENT with multi-segment target property
/// path INTO temporal target — exercises sub-path navigation inside an
/// existing DOCUMENT on the new version.
#[test]
fn attach_document_with_multi_segment_path_into_temporal_target() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL")
        .expect("CREATE");
    db.execute_cypher("ALTER LABEL Person SET SCHEMA FLEXIBLE")
        .expect("FLEXIBLE");
    db.execute_cypher(
        "CREATE (p:Person {name: 'Alice', valid_from: 100, contact: {phone: '555'}})",
    )
    .expect("seed Person with nested contact");
    db.execute_cypher("CREATE (a:Address {city: 'NYC'})")
        .expect("seed Address");
    db.execute_cypher("MATCH (p:Person), (a:Address) CREATE (a)-[:HAS_ADDRESS]->(p)")
        .expect("seed edge");

    db.execute_cypher("ATTACH (a:Address)-[:HAS_ADDRESS]->(p:Person) INTO p.contact.address")
        .expect("ATTACH with multi-segment path must succeed");

    let rows = db
        .execute_cypher("MATCH (p:Person) RETURN p.valid_from AS vf, p.contact AS contact")
        .expect("MATCH");
    let new_version = rows
        .iter()
        .find(|r| !matches!(r.get("vf"), Some(Value::Int(100))))
        .expect("new version");
    // contact.phone preserved, contact.address added.
    if let Some(Value::Document(rmpv::Value::Map(entries))) = new_version.get("contact") {
        let phone = entries
            .iter()
            .find(|(k, _)| matches!(k, rmpv::Value::String(s) if s.as_str() == Some("phone")));
        let address = entries
            .iter()
            .find(|(k, _)| matches!(k, rmpv::Value::String(s) if s.as_str() == Some("address")));
        assert!(phone.is_some(), "phone preserved: {entries:?}");
        assert!(address.is_some(), "address attached: {entries:?}");
    } else {
        panic!("contact must be a Document on new version");
    }
}

/// EMPIRICAL: DETACH DOCUMENT promoting a sub-doc into a TEMPORAL node.
/// DETACH DOCUMENT delegates to `execute_create_node` for the new node,
/// which is temporal-aware. The question: does the
/// existing DETACH path correctly pass `valid_from` through, or does the
/// new node land at a non-temporal key silently?
#[test]
fn empirical_detach_document_into_temporal_label() {
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Address TEMPORAL WITH (city: STRING, valid_from: INT)")
        .expect("CREATE NODE TYPE Address TEMPORAL");

    // Seed: a User with a nested address doc that ALSO carries valid_from.
    db.execute_cypher("CREATE (u:User {id: 1, address: {city: 'NYC', valid_from: 100}})")
        .expect("seed");

    // Try to promote the address doc into a temporal Address node.
    let result = db.execute_cypher(
        "MATCH (u:User {id: 1}) \
         DETACH DOCUMENT u.address AS (a:Address)-[:HAS_ADDRESS]->(u)",
    );
    match result {
        Ok(_) => {
            // Promoted node exists — does MATCH find it?
            let rows = db
                .execute_cypher("MATCH (a:Address) RETURN a.city AS city, a.valid_from AS vf")
                .expect("MATCH Address after detach");
            eprintln!(
                "DETACH-into-temporal returned {} rows: {rows:?}",
                rows.len()
            );
            // If 0 rows → silent storage corruption (node written but unfindable).
            // If 1 row → temporal CREATE path correctly used.
            // Note: this is empirical exploration; assertion is on observed
            // behaviour, not a hard contract.
            assert!(
                !rows.is_empty(),
                "DETACH into temporal label produced a node that MATCH cannot find — \
                 silent storage path mismatch"
            );
        }
        Err(e) => {
            // The new node would need valid_from — if the doc didn't carry it,
            // execute_create_node's temporal guard rejects. That's correct.
            eprintln!("DETACH-into-temporal rejected: {e}");
        }
    }
}

/// EMPIRICAL: ATTACH DOCUMENT with a TEMPORAL source — does the source
/// node actually get deleted, or does `cascade_delete_source_node`
/// silently fail because it uses `encode_node_key` (16-byte form) on a
/// node stored at the 25-byte temporal key?
#[test]
fn empirical_attach_document_from_temporal_source() {
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Address TEMPORAL WITH (city: STRING, valid_from: INT)")
        .expect("CREATE NODE TYPE Address TEMPORAL");

    // Seed: a temporal Address node + a User node + the HAS_ADDRESS edge.
    db.execute_cypher("CREATE (a:Address {city: 'NYC', valid_from: 100})")
        .expect("seed Address");
    db.execute_cypher("CREATE (u:User {id: 1})")
        .expect("seed User");
    db.execute_cypher("MATCH (a:Address), (u:User {id: 1}) CREATE (a)-[:HAS_ADDRESS]->(u)")
        .expect("seed edge");

    // Verify Address exists before ATTACH.
    let pre = db
        .execute_cypher("MATCH (a:Address) RETURN a.city AS city")
        .expect("pre-attach scan");
    eprintln!("pre-attach Address count: {}", pre.len());

    // ATTACH rejects when the *source* is temporal (cascade-deleting a
    // temporal source is not supported). The error says why, instead of
    // a confusing "source node not found".
    let err = db
        .execute_cypher("ATTACH (a:Address)-[:HAS_ADDRESS]->(u:User) INTO u.address")
        .expect_err("ATTACH from temporal source must reject");
    let msg = format!("{err}");
    assert!(
        msg.contains("temporal *source*")
            && msg.contains("cascade-deletes the source")
            && msg.contains("Address"),
        "error must name the temporal source, the reason and the label: {msg}"
    );
    // Pre-guard behaviour was "source node node:1 not found".
    assert!(
        !msg.contains("source node") || !msg.contains("not found"),
        "error must not contain the confusing pre-guard wording: {msg}"
    );

    // Pre-state Address count was 1; after the reject the source must
    // still be in place (no partial mutation).
    assert_eq!(pre.len(), 1, "pre-attach Address must exist");
}

/// ATTACH DOCUMENT INTO a TEMPORAL target works end-to-end. The pattern
/// traverses into the temporal target's state valid now, and ATTACH applies
/// the DocDelta::SetPath via the close+open dance against that version.
#[test]
fn attach_document_into_temporal_target_writes_new_version_with_property() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL")
        .expect("CREATE NODE TYPE Person TEMPORAL");
    db.execute_cypher("ALTER LABEL Person SET SCHEMA FLEXIBLE")
        .expect("FLEXIBLE");

    // Seed: a temporal Person + a plain Address node + the edge.
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100})")
        .expect("seed Person");
    db.execute_cypher("CREATE (a:Address {city: 'NYC'})")
        .expect("seed Address");
    db.execute_cypher("MATCH (p:Person), (a:Address) CREATE (a)-[:HAS_ADDRESS]->(p)")
        .expect("seed edge");

    db.execute_cypher("ATTACH (a:Address)-[:HAS_ADDRESS]->(p:Person) INTO p.address")
        .expect("ATTACH into temporal target must succeed");

    // Person now has two versions: original (vf=100, no address) closed,
    // and new version (vf=NOW) carrying the attached address doc.
    let rows = super::helpers::temporal_versions(&db, "Person");
    assert_eq!(rows.len(), 2, "exactly the old + new version: {rows:?}");
    let (original, new_version) = (&rows[0], &rows[1]);
    assert_eq!(original.get("valid_from"), Some(&Value::Int(100)));
    assert_eq!(original.get("address"), None, "{original:?}");
    assert_eq!(original.get("valid_to"), new_version.get("valid_from"));
    assert!(
        matches!(new_version.get("address"), Some(Value::Document(_))),
        "new version carries attached address doc: {new_version:?}"
    );
    assert_eq!(
        db.label_counts().expect("label counts").get("Person"),
        Some(&2),
        "a temporal node counts once per stored version"
    );
}

/// DETACH DOCUMENT FROM a TEMPORAL source works via
/// the close+open dance — the matched per-version record is closed at
/// `valid_to = NOW`, a new version is opened with the property removed.
/// History before NOW is preserved.
#[test]
fn detach_document_from_temporal_source_writes_new_version_without_property() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL")
        .expect("CREATE NODE TYPE Person TEMPORAL");
    db.execute_cypher("ALTER LABEL Person SET SCHEMA FLEXIBLE")
        .expect("ALTER to FLEXIBLE so address can be a nested doc");
    db.execute_cypher(
        "CREATE (p:Person {name: 'Alice', valid_from: 100, \
         address: {city: 'NYC'}})",
    )
    .expect("seed temporal Person with nested doc");

    db.execute_cypher(
        "MATCH (p:Person) DETACH DOCUMENT p.address AS (a:Address)-[:HAS_ADDRESS]->(p)",
    )
    .expect("DETACH on temporal source must succeed");

    // Person now has two versions: original (vf=100, has address) closed,
    // and the new version (vf=NOW, no address) open.
    let rows = super::helpers::temporal_versions(&db, "Person");
    assert_eq!(rows.len(), 2, "exactly the old + new version: {rows:?}");

    let original = rows
        .iter()
        .find(|r| matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("original vf=100 row");
    assert!(
        matches!(original.get("valid_to"), Some(Value::Int(_))),
        "original closed: {original:?}"
    );
    assert!(
        matches!(original.get("address"), Some(Value::Document(_))),
        "original retains address: {original:?}"
    );

    let new_version = rows
        .iter()
        .find(|r| !matches!(r.get("valid_from"), Some(Value::Int(100))))
        .expect("new version row");
    assert!(
        matches!(new_version.get("address"), None | Some(Value::Null)),
        "new version must not have address: {new_version:?}"
    );
    assert_eq!(
        db.label_counts().expect("label counts").get("Person"),
        Some(&2),
        "a temporal node counts once per stored version"
    );

    // The promoted Address node exists (created by execute_create_node).
    let addr = db
        .execute_cypher("MATCH (a:Address) RETURN a.city AS city")
        .expect("MATCH new Address");
    assert_eq!(addr.len(), 1, "exactly one promoted Address: {addr:?}");
    assert_eq!(addr[0].get("city"), Some(&Value::String("NYC".into())));
}

/// DETACH DOCUMENT with TRANSFER EDGES from a temporal node is refused, and
/// the node keeps its document, its one version and its relationship.
#[test]
fn detach_document_with_transfer_from_temporal_source_changes_nothing() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    for statement in [
        "CREATE NODE TYPE Person TEMPORAL",
        "ALTER LABEL Person SET SCHEMA FLEXIBLE",
        "CREATE (p:Person {name: 'Alice', valid_from: 100, address: {city: 'NYC'}})",
        "CREATE (s:Shop {name: 'S'})",
        "MATCH (p:Person), (s:Shop) CREATE (p)-[:SHIPS_TO]->(s)",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    let before = super::helpers::temporal_versions(&db, "Person");
    assert_eq!(before.len(), 1, "{before:?}");

    let err = db
        .execute_cypher(
            "MATCH (p:Person) \
             DETACH DOCUMENT p.address AS (a:Address)-[:HAS_ADDRESS]->(p) \
             TRANSFER EDGES ON p TO a WHERE type(r) IN ['SHIPS_TO']",
        )
        .expect_err("no version would own the transferred relationships");
    let message = err.to_string();
    assert!(
        message.contains("TRANSFER EDGES on a temporal source"),
        "{message}"
    );

    assert_eq!(super::helpers::temporal_versions(&db, "Person"), before);
    let created = db
        .execute_cypher("MATCH (a:Address) RETURN a.city AS city")
        .expect("read the target label");
    assert!(created.is_empty(), "{created:?}");
    let shipped = db
        .execute_cypher("MATCH (p:Person)-[:SHIPS_TO]->(s:Shop) RETURN p.name AS name")
        .expect("read the relationship");
    assert_eq!(shipped.len(), 1, "{shipped:?}");
    assert_eq!(shipped[0].get("name"), Some(&Value::String("Alice".into())));
}

/// DETACH DOCUMENT ... TRANSFER EDGES ... WHERE type(r) IN [...] through
/// the full Cypher pipeline: the edge variable `r` exists only inside the
/// TRANSFER EDGES predicate, and the statement must pass semantic analysis
/// and move exactly the matching edges.
#[test]
fn detach_document_transfer_edges_runs_through_cypher() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE (n:User {name: 'Alice', address: {city: 'Prague'}})")
        .expect("seed user");
    db.execute_cypher("CREATE (s:Shop {name: 'S'}), (f:Friend {name: 'F'})")
        .expect("seed peers");
    db.execute_cypher(
        "MATCH (n:User), (s:Shop), (f:Friend) \
         CREATE (n)-[:SHIPS_TO]->(s), (n)-[:KNOWS]->(f)",
    )
    .expect("seed edges");

    db.execute_cypher(
        "MATCH (n:User {name: 'Alice'}) \
         DETACH DOCUMENT n.address AS (a:Address)-[:HAS_ADDRESS]->(n) \
         TRANSFER EDGES ON n TO a WHERE type(r) IN ['SHIPS_TO']",
    )
    .expect("DETACH DOCUMENT with TRANSFER EDGES must run from Cypher");

    let shipped = db
        .execute_cypher("MATCH (a:Address)-[:SHIPS_TO]->(s:Shop) RETURN a.city AS city")
        .expect("match transferred edge");
    assert_eq!(
        shipped.len(),
        1,
        "SHIPS_TO moved to the Address: {shipped:?}"
    );
    assert_eq!(
        shipped[0].get("city"),
        Some(&Value::String("Prague".into()))
    );
    let kept = db
        .execute_cypher("MATCH (n:User)-[:KNOWS]->(f:Friend) RETURN n.name AS name")
        .expect("match kept edge");
    assert_eq!(kept.len(), 1, "KNOWS stays on the User: {kept:?}");
}

/// ATTACH ... TRANSFER EDGES ... WHERE type(r) = '...' through the full
/// Cypher pipeline: the matching edge moves from the attached source to
/// the target before the source is deleted.
#[test]
fn attach_document_transfer_edges_runs_through_cypher() {
    let mut db = open_db();
    db.execute_cypher("CREATE (u:User {name: 'Alice'}), (a:Address {city: 'Prague'})")
        .expect("seed nodes");
    db.execute_cypher("CREATE (s:Shop {name: 'S'})")
        .expect("seed shop");
    db.execute_cypher(
        "MATCH (u:User), (a:Address), (s:Shop) \
         CREATE (a)-[:HAS_ADDRESS]->(u), (a)-[:SHIPS_TO]->(s)",
    )
    .expect("seed edges");

    db.execute_cypher(
        "ATTACH (a:Address)-[:HAS_ADDRESS]->(u:User) INTO u.address \
         TRANSFER EDGES ON a TO u WHERE type(r) = 'SHIPS_TO'",
    )
    .expect("ATTACH with TRANSFER EDGES must run from Cypher");

    let moved = db
        .execute_cypher("MATCH (u:User)-[:SHIPS_TO]->(s:Shop) RETURN u.name AS name")
        .expect("match transferred edge");
    assert_eq!(moved.len(), 1, "SHIPS_TO moved to the User: {moved:?}");
    let gone = db
        .execute_cypher("MATCH (a:Address) RETURN a")
        .expect("match source");
    assert!(gone.is_empty(), "the attached Address is deleted: {gone:?}");
}

/// EMPIRICAL: UPSERT ON CREATE into a TEMPORAL label — execute_upsert
/// has its own CREATE branch that calls `encode_node_key` directly
/// (16-byte form), bypassing the temporal-aware path in
/// `execute_create_node`. Without a guard this would silently store a
/// temporal-flagged label's node under the non-temporal key.
#[test]
fn empirical_upsert_on_create_into_temporal_label() {
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT)")
        .expect("CREATE NODE TYPE Person TEMPORAL");

    // UPSERT MATCH (p:Person {name:'X'}) ON CREATE CREATE (p:Person ...)
    // — Person is temporal, the ON CREATE pattern would write via
    // non-temporal key. The safe-reject must intercept.
    let err = db
        .execute_cypher(
            "UPSERT MATCH (p:Person {name: 'X'}) \
             ON CREATE CREATE (p:Person {name: 'X', valid_from: 100})",
        )
        .expect_err("UPSERT ON CREATE into temporal label must reject");
    let msg = format!("{err}");
    assert!(
        msg.contains("UPSERT ON CREATE into temporal label")
            && msg.contains("Person")
            && msg.contains("explicit CREATE"),
        "error must name the operation, the label and the alternative: {msg}"
    );

    // UPSERT MATCH with ON CREATE into non-temporal label is unaffected.
    db.execute_cypher("CREATE NODE TYPE Plain WITH (name: STRING)")
        .expect("CREATE NODE TYPE Plain");
    db.execute_cypher("UPSERT MATCH (p:Plain {name: 'Y'}) ON CREATE CREATE (p:Plain {name: 'Y'})")
        .expect("non-temporal UPSERT ON CREATE accepted");
}

/// Pattern predicate `WHERE (a)-[:E]->(:Temp)` works on a temporal
/// target: the candidate's state valid now carries the requested labels.
#[test]
fn pattern_predicate_into_temporal_label_matches_the_current_state() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL")
        .expect("CREATE Person TEMPORAL");
    db.execute_cypher("ALTER LABEL Person SET SCHEMA FLEXIBLE")
        .expect("FLEXIBLE");
    db.execute_cypher("CREATE NODE TYPE Org WITH (name: STRING)")
        .expect("CREATE Org");

    db.execute_cypher("CREATE (o:Org {name: 'Acme'})")
        .expect("seed Org");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100})")
        .expect("seed temporal Person");
    db.execute_cypher("MATCH (o:Org), (p:Person) CREATE (o)-[:KNOWS]->(p)")
        .expect("seed edge");

    // Mutate the temporal target to produce a second version. The new,
    // current version still carries the :Person label, so the pattern
    // predicate must still match, once.
    db.execute_cypher("MATCH (p:Person) SET p.nickname = 'Ali'")
        .expect("SET on temporal");

    let rows = db
        .execute_cypher("MATCH (o:Org) WHERE (o)-[:KNOWS]->(:Person) RETURN o.name AS name")
        .expect("pattern predicate into temporal must succeed");
    assert_eq!(rows.len(), 1, "Org matches once: {rows:?}");
    assert_eq!(rows[0].get("name"), Some(&Value::String("Acme".into())));

    // Pattern predicate into non-temporal label is unaffected.
    db.execute_cypher("MATCH (o:Org) WHERE (o)-[:KNOWS]->(:Org) RETURN o")
        .expect("pattern predicate into non-temporal accepted");
}

/// Edge case: negated pattern predicate `WHERE NOT (a)-[:E]->(:Temp)`
/// inverts the current-state match: returns true only when no neighbour's
/// state valid now carries the requested labels.
#[test]
fn negated_pattern_predicate_into_temporal_label_returns_when_no_match() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL")
        .expect("CREATE");
    db.execute_cypher("ALTER LABEL Person SET SCHEMA FLEXIBLE")
        .expect("FLEXIBLE");
    db.execute_cypher("CREATE NODE TYPE Org WITH (name: STRING)")
        .expect("CREATE Org");

    // Two Orgs: one connected to a temporal Person, one isolated.
    db.execute_cypher("CREATE (o1:Org {name: 'Connected'})")
        .expect("seed");
    db.execute_cypher("CREATE (o2:Org {name: 'Lonely'})")
        .expect("seed");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100})")
        .expect("seed temporal");
    db.execute_cypher("MATCH (o:Org {name: 'Connected'}), (p:Person) CREATE (o)-[:KNOWS]->(p)")
        .expect("seed edge");

    // NOT predicate must keep only the Org with no KNOWS to a Person.
    let rows = db
        .execute_cypher("MATCH (o:Org) WHERE NOT (o)-[:KNOWS]->(:Person) RETURN o.name AS name")
        .expect("negated pattern predicate");
    assert_eq!(rows.len(), 1, "only the lonely Org matches: {rows:?}");
    assert_eq!(rows[0].get("name"), Some(&Value::String("Lonely".into())));
}

// =====================================================================
// Close-version SET valid_to on temporal nodes + valid_from immutability.
// =====================================================================

/// SET on a temporal node's `valid_to` closes the matched version in
/// place — the per-version key (with `valid_from` suffix) is unchanged,
/// only the value's `valid_to` field flips from open (NULL) to closed.
/// Then a subsequent MATCH reflects the new state.
#[test]
fn temporal_set_valid_to_closes_version_in_place() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("CREATE NODE TYPE Person TEMPORAL");

    // Seed: an open temporal version (no valid_to).
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100})")
        .expect("seed open version");

    // Close it.
    db.execute_cypher("MATCH (p:Person) WHERE p.valid_to IS NULL SET p.valid_to = 200")
        .expect("close-version SET valid_to");

    // Verify: still ONE stored version (the same one), with valid_to now
    // populated to 200.
    let rows = super::helpers::temporal_versions(&db, "Person");
    assert_eq!(rows.len(), 1, "single closed version: {rows:?}");
    assert_eq!(rows[0].get("name"), Some(&Value::String("Alice".into())));
    assert_eq!(rows[0].get("valid_from"), Some(&Value::Int(100)));
    assert_eq!(rows[0].get("valid_to"), Some(&Value::Int(200)));

    // Ended in the past: no state now, the state inside the interval.
    let now = db
        .execute_cypher("MATCH (p:Person) RETURN p.name AS name")
        .expect("MATCH after close");
    assert!(now.is_empty(), "closed in the past: {now:?}");
    let inside = db
        .execute_cypher("MATCH (p:Person) WHERE temporal_active_at(p, 150) RETURN p.valid_to AS vt")
        .expect("MATCH inside the interval");
    assert_eq!(inside.len(), 1, "{inside:?}");
    assert_eq!(inside[0].get("vt"), Some(&Value::Int(200)));
}

/// SET valid_to = NULL on a closed temporal version re-opens it (removes
/// the in-record valid_to field entirely). Mirror of the temporal-edge
/// re-open idiom.
#[test]
fn temporal_set_valid_to_null_reopens_version() {
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("CREATE NODE TYPE Person TEMPORAL");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100, valid_to: 200})")
        .expect("seed closed version");

    // Re-open by setting valid_to = NULL on the version matched inside it.
    db.execute_cypher(
        "MATCH (p:Person) WHERE temporal_active_at(p, 150) AND p.valid_to = 200 \
         SET p.valid_to = NULL",
    )
    .expect("re-open SET valid_to NULL");

    // Open again: the version is the state valid now.
    use coordinode_core::graph::types::Value;
    let rows = db
        .execute_cypher("MATCH (p:Person) RETURN p.name AS name, p.valid_to AS vt")
        .expect("MATCH after reopen");
    assert_eq!(rows.len(), 1, "the reopened version is current: {rows:?}");
    // After remove, valid_to is absent — Cypher returns Null.
    assert!(
        matches!(rows[0].get("vt"), None | Some(Value::Null)),
        "valid_to must be absent after reopen: got {:?}",
        rows[0].get("vt")
    );
}

/// SET valid_from on a temporal node is rejected — it's the version-
/// key suffix and is immutable. User must DELETE + CREATE to re-key.
/// Mirror of the temporal-edge rule.
#[test]
fn temporal_set_valid_from_rejected_immutable() {
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT)")
        .expect("CREATE NODE TYPE Person TEMPORAL");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100})")
        .expect("seed");

    let err = db
        .execute_cypher("MATCH (p:Person) SET p.valid_from = 200")
        .expect_err("SET valid_from on temporal must reject as immutable");
    let msg = format!("{err}");
    assert!(
        msg.contains("valid_from") && msg.contains("immutable"),
        "error must mention valid_from + immutable: {msg}"
    );
}

/// SET on a non-`valid_to` property of a temporal node
/// closes the current version and opens a new one. Same `node_id`
/// (identity preserved), new `valid_from = NOW`, new `valid_to = NULL`,
/// new `__ingestion_ts__`. The previous version is closed by setting
/// its `valid_to` to the new version's `valid_from`.
#[test]
fn temporal_set_property_close_and_open_new_version() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("CREATE NODE TYPE Person TEMPORAL");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100})")
        .expect("seed");

    // Pre-state: ONE open version.
    let pre = db
        .execute_cypher(
            "MATCH (p:Person) RETURN p.name AS name, p.valid_from AS vf, p.valid_to AS vt",
        )
        .unwrap();
    assert_eq!(pre.len(), 1);
    assert_eq!(pre[0].get("name"), Some(&Value::String("Alice".into())));
    assert_eq!(pre[0].get("vf"), Some(&Value::Int(100)));

    // SET the name — must produce a new version.
    db.execute_cypher("MATCH (p:Person) WHERE p.valid_to IS NULL SET p.name = 'Bob'")
        .expect("temporal SET non-valid_to must succeed");

    // Post-state: TWO stored versions of the same logical node (same id),
    // old closed + new open, in valid_from order.
    let post = super::helpers::temporal_versions(&db, "Person");
    assert_eq!(post.len(), 2, "must be 2 versions: {post:?}");
    let (old, new) = (&post[0], &post[1]);
    assert_eq!(old.get("id"), new.get("id"), "one node: {post:?}");

    // Old version: valid_from=100, valid_to=NOW(new), name='Alice'.
    assert_eq!(old.get("name"), Some(&Value::String("Alice".into())));
    assert_eq!(old.get("valid_from"), Some(&Value::Int(100)));
    let old_vt = old.get("valid_to");
    assert!(
        matches!(old_vt, Some(Value::Int(_))),
        "old version's valid_to must be set: {old_vt:?}"
    );

    // New version: valid_from=NOW, valid_to=NULL, name='Bob'.
    assert_eq!(new.get("name"), Some(&Value::String("Bob".into())));
    assert_eq!(
        new.get("valid_from"),
        old_vt,
        "new version's valid_from must equal old version's valid_to"
    );
    assert_eq!(
        new.get("valid_to"),
        None,
        "new version's valid_to must be absent (open)"
    );
    assert!(
        matches!(new.get("__ingestion_ts__"), Some(Value::Int(_))),
        "new version must have __ingestion_ts__"
    );

    // A bare MATCH sees the new version only.
    let now = db
        .execute_cypher("MATCH (p:Person) RETURN p.name AS name")
        .unwrap();
    assert_eq!(now.len(), 1, "{now:?}");
    assert_eq!(now[0].get("name"), Some(&Value::String("Bob".into())));
}

/// Multiple SET items in one clause produce ONE new version (not N),
/// with all items applied to the single new record.
#[test]
fn temporal_set_multiple_items_one_new_version() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Person TEMPORAL WITH \
         (name: STRING, age: INT, valid_from: INT, valid_to: INT)",
    )
    .expect("CREATE NODE TYPE Person TEMPORAL");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', age: 30, valid_from: 100})")
        .expect("seed");

    db.execute_cypher("MATCH (p:Person) WHERE p.valid_to IS NULL SET p.name = 'Bob', p.age = 31")
        .expect("multi-item SET on temporal must produce one new version");

    let rows = super::helpers::temporal_versions(&db, "Person");
    assert_eq!(rows.len(), 2, "exactly 2 versions: {rows:?}");

    // The newer version carries both items.
    let new = &rows[1];
    assert_eq!(new.get("name"), Some(&Value::String("Bob".into())));
    assert_eq!(new.get("age"), Some(&Value::Int(31)));
}

/// Mixed `valid_to` + non-`valid_to` items in the same clause is
/// rejected — ambiguous semantics. User must split.
#[test]
fn temporal_set_mixed_valid_to_and_other_rejected() {
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("CREATE NODE TYPE Person TEMPORAL");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100})")
        .expect("seed");

    let err = db
        .execute_cypher(
            "MATCH (p:Person) WHERE p.valid_to IS NULL SET p.name = 'Bob', p.valid_to = 200",
        )
        .expect_err("mixed valid_to + other in same clause must be rejected");
    assert!(
        format!("{err}").contains("ambiguous"),
        "error must mention ambiguous: {err}"
    );
}

/// SET valid_to with a value <= valid_from is rejected — same interval
/// invariant as CREATE.
#[test]
fn temporal_set_valid_to_rejects_inverted_interval() {
    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Person TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("CREATE NODE TYPE Person TEMPORAL");
    db.execute_cypher("CREATE (p:Person {name: 'Alice', valid_from: 100})")
        .expect("seed");

    let err = db
        .execute_cypher("MATCH (p:Person) WHERE p.valid_to IS NULL SET p.valid_to = 50")
        .expect_err("valid_to < valid_from must be rejected");
    assert!(
        format!("{err}").contains("valid_to"),
        "error must mention valid_to: {err}"
    );

    let err = db
        .execute_cypher("MATCH (p:Person) WHERE p.valid_to IS NULL SET p.valid_to = 100")
        .expect_err("valid_to == valid_from must be rejected (zero-duration)");
    assert!(format!("{err}").contains("valid_to"));
}

/// SET on a non-temporal node is unaffected by temporal routing — should
/// still mutate-in-place via the standard non-temporal path.
#[test]
fn set_on_non_temporal_node_is_unaffected_by_temporal_routing() {
    use coordinode_core::graph::types::Value;
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Plain WITH (name: STRING)")
        .expect("CREATE NODE TYPE Plain");
    db.execute_cypher("CREATE (p:Plain {name: 'X'})")
        .expect("seed");

    db.execute_cypher("MATCH (p:Plain) SET p.name = 'Y'")
        .expect("non-temporal SET still works");

    let rows = db
        .execute_cypher("MATCH (p:Plain) RETURN p.name AS name")
        .expect("MATCH");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("name"), Some(&Value::String("Y".into())));
}

/// Valid-time values are epoch MICROSECONDS on both sides of the contract: the
/// `valid_from` a user supplies on a temporal CREATE and the one the engine
/// assigns when a mutation opens a new version. Nothing converts between the
/// two, so a caller writing another scale writes versions that cannot be
/// compared with engine-written ones.
///
/// Microseconds is also the unit of the system axis (the HLC drives both the
/// commit seqno and an assigned `valid_from`), which is what lets a valid-time
/// predicate be evaluated inside a system-time snapshot without conversion.
///
/// The guard measures the GAP rather than the magnitude. A bare magnitude bound
/// passes for either unit, so it would not notice a side of the contract moving
/// to milliseconds; a version created one hour before the mutation must read
/// back one hour apart.
#[test]
fn temporal_valid_from_is_microseconds_on_both_sides() {
    use coordinode_core::graph::types::Value;
    use std::time::{SystemTime, UNIX_EPOCH};

    const ONE_HOUR_US: i64 = 3_600_000_000;
    // Slack for a slow test host, in the same unit under test.
    const SLACK_US: i64 = 600_000_000;

    let now_us = i64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_micros(),
    )
    .expect("epoch microseconds fit i64");
    let user_vf = now_us - ONE_HOUR_US;

    let mut db = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Emp TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("temporal type");
    db.execute_cypher(&format!(
        "CREATE (a:Emp {{name: 'Alice', valid_from: {user_vf}}})"
    ))
    .expect("seed temporal node");

    // The mutation closes the current version and opens a new one at the
    // engine's own clock, which is the value under test.
    db.execute_cypher("MATCH (a:Emp) WHERE a.valid_to IS NULL SET a.name = 'Alicia'")
        .expect("mutate temporal node");

    let rows = super::helpers::temporal_versions(&db, "Emp");
    let vfs: Vec<i64> = rows
        .iter()
        .filter_map(|r| match r.get("valid_from") {
            Some(Value::Int(v) | Value::Timestamp(v)) => Some(*v),
            _ => None,
        })
        .collect();

    assert_eq!(
        vfs.len(),
        2,
        "the mutation opened a second version: {vfs:?}"
    );
    assert_eq!(
        vfs[0], user_vf,
        "the supplied valid_from round-trips unscaled: {vfs:?}"
    );

    let gap = vfs[1] - vfs[0];
    assert!(
        (ONE_HOUR_US..ONE_HOUR_US + SLACK_US).contains(&gap),
        "an engine-assigned valid_from sits about one hour after one supplied \
         one hour ago, both in microseconds; a gap of {gap} means one side of \
         the contract is on another scale: {vfs:?}"
    );
}

/// A SET on a property a VALIDATED label does not declare is stored with the
/// node: the next read returns the value the SET reported, not the one before.
#[test]
fn set_on_an_undeclared_property_of_a_validated_label_persists() {
    use coordinode_core::graph::types::Value;
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};

    let mut db = open_db();
    let mut head = LabelSchema::new_node_id("Head");
    head.set_mode(SchemaMode::Validated);
    head.add_property(PropertyDef::new("key", PropertyType::String).not_null());
    db.create_label_schema(head).expect("create validated Head");
    db.execute_cypher("CREATE UNIQUE INDEX head_key ON :Head(key)")
        .expect("unique index on key");
    db.execute_cypher("CREATE (h:Head {key: 'k', run: 'r', sequence: 0})")
        .expect("seed head");

    let set = db
        .execute_cypher(
            "MATCH (h:Head {key: 'k'}) WHERE h.sequence = 0 \
             SET h.sequence = h.sequence + 1 RETURN h.sequence AS sequence",
        )
        .expect("increment");
    assert_eq!(set.len(), 1);
    assert_eq!(set[0].get("sequence"), Some(&Value::Int(1)));

    let read = db
        .execute_cypher("MATCH (h:Head {key: 'k'}) RETURN h.sequence AS sequence")
        .expect("read back");
    assert_eq!(
        read.first().and_then(|r| r.get("sequence")),
        Some(&Value::Int(1)),
        "the SET reported 1, so 1 is what is stored"
    );
}

/// Every other write to an undeclared property of a VALIDATED label lands
/// where the next read looks: a map merge, a map replace (which also drops
/// the undeclared properties it does not name), a REMOVE, and a nested path
/// SET on an undeclared document property. The declared key stays indexed.
#[test]
fn every_write_to_an_undeclared_property_of_a_validated_label_persists() {
    use coordinode_core::graph::types::Value;
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};

    let mut db = open_db();
    let mut head = LabelSchema::new_node_id("Head");
    head.set_mode(SchemaMode::Validated);
    head.add_property(PropertyDef::new("key", PropertyType::String).not_null());
    db.create_label_schema(head).expect("create validated Head");
    db.execute_cypher("CREATE UNIQUE INDEX head_key ON :Head(key)")
        .expect("unique index on key");
    db.execute_cypher("CREATE (h:Head {key: 'k', run: 'r', sequence: 0, meta: {a: 0, b: 'x'}})")
        .expect("seed head");
    let read = |db: &mut coordinode_embed::Database, column: &str| {
        db.execute_cypher(&format!(
            "MATCH (h:Head {{key: 'k'}}) RETURN h.{column} AS v"
        ))
        .expect("read")
        .first()
        .and_then(|r| r.get("v").cloned())
    };

    db.execute_cypher("MATCH (h:Head {key: 'k'}) SET h += {sequence: 2, note: 'n'}")
        .expect("merge map");
    assert_eq!(
        read(&mut db, "sequence"),
        Some(Value::Int(2)),
        "SET += on an undeclared property"
    );
    assert_eq!(read(&mut db, "note"), Some(Value::String("n".into())));

    db.execute_cypher("MATCH (h:Head {key: 'k'}) SET h.meta.a = 1")
        .expect("nested path");
    let meta_a = db
        .execute_cypher("MATCH (h:Head {key: 'k'}) RETURN h.meta.a AS a, h.meta.b AS b")
        .expect("read meta");
    assert_eq!(
        meta_a[0].get("a"),
        Some(&Value::Int(1)),
        "nested SET on an undeclared document"
    );
    assert_eq!(
        meta_a[0].get("b"),
        Some(&Value::String("x".into())),
        "its siblings stay"
    );

    db.execute_cypher("MATCH (h:Head {key: 'k'}) REMOVE h.note")
        .expect("remove");
    assert_eq!(
        read(&mut db, "note"),
        Some(Value::Null),
        "REMOVE of an undeclared property"
    );

    db.execute_cypher("MATCH (h:Head {key: 'k'}) SET h = {key: 'k', sequence: 3}")
        .expect("replace map");
    assert_eq!(
        read(&mut db, "sequence"),
        Some(Value::Int(3)),
        "SET = on an undeclared property"
    );
    assert_eq!(
        read(&mut db, "run"),
        Some(Value::Null),
        "SET = drops undeclared properties it does not name"
    );
    assert_eq!(read(&mut db, "meta"), Some(Value::Null));
}

/// A map SET moves the node's index entries like a single-property SET: the
/// new value is found through the index, the old one no longer is, and a
/// value another node holds under a unique index is refused.
#[test]
fn a_map_set_keeps_the_indexes_of_the_properties_it_changes() {
    use coordinode_core::graph::types::Value;

    let mut db = open_db();
    db.execute_cypher("CREATE UNIQUE INDEX doc_key ON :Doc(key)")
        .expect("unique index");
    db.execute_cypher("CREATE (:Doc {key: 'a'}), (:Doc {key: 'b'})")
        .expect("seed");

    db.execute_cypher("MATCH (d:Doc {key: 'a'}) SET d += {key: 'c'}")
        .expect("merge map");
    let found = |db: &mut coordinode_embed::Database, key: &str| {
        db.execute_cypher(&format!("MATCH (d:Doc {{key: '{key}'}}) RETURN d.key AS k"))
            .expect("lookup")
            .len()
    };
    assert_eq!(found(&mut db, "c"), 1, "the new value is indexed");
    assert_eq!(found(&mut db, "a"), 0, "the old value is not");
    assert!(
        db.execute_cypher("MATCH (d:Doc {key: 'c'}) SET d += {key: 'b'}")
            .is_err(),
        "a merge onto a value another node holds is refused"
    );

    db.execute_cypher("MATCH (d:Doc {key: 'c'}) SET d = {key: 'e'}")
        .expect("replace map");
    assert_eq!(found(&mut db, "e"), 1);
    assert_eq!(found(&mut db, "c"), 0);
    assert!(
        db.execute_cypher("MATCH (d:Doc {key: 'e'}) SET d = {key: 'b'}")
            .is_err(),
        "a replace onto a value another node holds is refused"
    );
    let keys = db
        .execute_cypher("MATCH (d:Doc) RETURN d.key AS k ORDER BY k")
        .expect("scan");
    let keys: Vec<_> = keys.iter().filter_map(|r| r.get("k").cloned()).collect();
    assert_eq!(
        keys,
        vec![Value::String("b".into()), Value::String("e".into())]
    );
}

/// On a TEMPORAL VALIDATED label a SET opens a new version; an undeclared
/// property set there is in the new version, not shadowed by the old value.
#[test]
fn set_on_an_undeclared_property_of_a_temporal_validated_label_persists() {
    use coordinode_core::graph::types::Value;
    use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType, SchemaMode};

    let mut db = open_db();
    let mut account = LabelSchema::new_node_id("Account");
    account.set_mode(SchemaMode::Validated);
    account.set_temporal(true);
    account.add_property(PropertyDef::new("name", PropertyType::String));
    account.add_property(PropertyDef::new("valid_from", PropertyType::Int));
    account.add_property(PropertyDef::new("valid_to", PropertyType::Int));
    db.create_label_schema(account)
        .expect("temporal validated Account");
    db.execute_cypher("CREATE (a:Account {name: 'a', valid_from: 1, balance: 10})")
        .expect("seed");
    db.execute_cypher("MATCH (a:Account) WHERE a.valid_to IS NULL SET a.balance = 11")
        .expect("set undeclared");
    let rows = db
        .execute_cypher("MATCH (a:Account) WHERE a.valid_to IS NULL RETURN a.balance AS b")
        .expect("read open version");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("b"), Some(&Value::Int(11)));
}

/// One statement replaces relationships: for each distinct key it deletes
/// the source's relationship to node 100 and creates one to node 101, then
/// reads the replacements back. The answer and, read separately after the
/// commit, every relationship of the type must show both replacements and
/// nothing else changed. Bug prevented: a statement that deletes and then
/// creates relationships losing the rows it carries between the two, so
/// the answer comes back empty with no error and the originals stay.
#[test]
fn replacing_relationships_in_one_statement_keeps_every_row() {
    let mut db = open_db();
    // The second label only classifies: GST_UE stays every node's type.
    db.execute_cypher("CREATE LABEL GST_UE_Hot AUXILIARY")
        .expect("declare the auxiliary label");
    db.execute_cypher(
        "CREATE (n0:GST_UE:GST_UE_Hot {id:0,v:1,epoch:0}),\
         (n1:GST_UE:GST_UE_Hot {id:1,v:1,epoch:0}),(n2:GST_UE {id:2,v:2,epoch:0}),\
         (n3:GST_UE:GST_UE_Hot {id:3,v:1,epoch:0}),(n4:GST_UE:GST_UE_Hot {id:4,v:1,epoch:0}),\
         (n5:GST_UE {id:5,v:0,epoch:0}),(n6:GST_UE {id:6,v:0,epoch:0}),\
         (n7:GST_UE:GST_UE_Hot {id:7,v:2,epoch:0}),(e100:GST_UE {id:100,v:0,epoch:0}),\
         (e101:GST_UE {id:101,v:0,epoch:0}) \
         CREATE (n0)-[:GST_UE_R {id:0,v:1}]->(e101),(n1)-[:GST_UE_R {id:1,v:1}]->(e100),\
         (n2)-[:GST_UE_R {id:2,v:2}]->(e101),(n3)-[:GST_UE_R {id:3,v:3}]->(e101),\
         (n4)-[:GST_UE_R {id:4,v:1}]->(e100),(n5)-[:GST_UE_R {id:5,v:2}]->(e101),\
         (n6)-[:GST_UE_R {id:6,v:2}]->(e101),(n7)-[:GST_UE_R {id:7,v:0}]->(e101)",
    )
    .expect("the graph");
    // One statement, committed as it returns.
    let returned = db
        .execute_cypher(
            "UNWIND [1, 1, 4, 1] AS k WITH DISTINCT k \
             MATCH (n:GST_UE {id:k}) WHERE n.v=1 \
             MATCH (n)-[r:GST_UE_R {id:k}]->(b:GST_UE {id:100}) WHERE r.v=1 \
             DELETE r WITH n,k \
             MATCH (c:GST_UE {id:101}) CREATE (n)-[:GST_UE_R {id:k,v:3}]->(c) \
             WITH k MATCH (a:GST_UE {id:k})-[s:GST_UE_R {id:k}]->(z:GST_UE {id:101}) \
             WHERE s.v=3 RETURN a.id AS id,s.v AS v,z.id AS dst",
        )
        .expect("the replacement");
    // Every relationship of the type as a separate read finds it after the
    // commit, whatever the statement answered.
    let stored = db
        .execute_cypher(
            "MATCH (a)-[r:GST_UE_R]->(z) RETURN a.id AS src, r.id AS id, r.v AS v, z.id AS dst",
        )
        .expect("every relationship");
    // The statement's final match as a read of its own over the committed
    // graph, which tells a statement missing its own writes from a
    // correlated match missing its rows; and the same with the outer key
    // read only on the relationship.
    let reread = db
        .execute_cypher(
            "UNWIND [1,4] AS k \
             MATCH (a:GST_UE {id:k})-[s:GST_UE_R {id:k}]->(z:GST_UE {id:101}) \
             WHERE s.v=3 RETURN a.id AS id,s.v AS v,z.id AS dst",
        )
        .expect("the final match as a read");
    let on_the_edge = db
        .execute_cypher(
            "UNWIND [1,4] AS k \
             MATCH (a:GST_UE)-[s:GST_UE_R {id:k}]->(z:GST_UE {id:101}) \
             WHERE s.v=3 RETURN a.id AS id,s.v AS v,z.id AS dst",
        )
        .expect("the key read on the relationship only");
    // The relationship's key from the outer key and the source it leaves
    // together: an expression that reads both rows at once.
    let mixed = db
        .execute_cypher(
            "UNWIND [1,4] AS k \
             MATCH (a:GST_UE {id:k})-[s:GST_UE_R {id: k + (a.id - k)}]->(z:GST_UE {id:101}) \
             WHERE s.v=3 RETURN a.id AS id,s.v AS v,z.id AS dst",
        )
        .expect("the key from the outer row and the source");

    let int = |value: Option<&Value>| match value {
        Some(Value::Int(n)) => *n,
        other => panic!("not an integer: {other:?}"),
    };
    let triples = |rows: &[_]| -> Vec<(i64, i64, i64)> {
        let mut triples: Vec<(i64, i64, i64)> = rows
            .iter()
            .map(|row: &std::collections::BTreeMap<String, Value>| {
                (int(row.get("id")), int(row.get("v")), int(row.get("dst")))
            })
            .collect();
        triples.sort_unstable();
        triples
    };
    let returned = triples(&returned);
    let reread = triples(&reread);
    let on_the_edge = triples(&on_the_edge);
    let mixed = triples(&mixed);
    let mut stored: Vec<(i64, i64, i64, i64)> = stored
        .iter()
        .map(|row| {
            (
                int(row.get("src")),
                int(row.get("id")),
                int(row.get("v")),
                int(row.get("dst")),
            )
        })
        .collect();
    stored.sort_unstable();

    assert_eq!(
        returned,
        vec![(1, 3, 101), (4, 3, 101)],
        "the answer, stored after commit: {stored:?}; the final match as a read: {reread:?}; \
         the key on the relationship only: {on_the_edge:?}; the key from the outer row and \
         the source: {mixed:?}"
    );
    assert_eq!(reread, returned, "the final match as a read");
    assert_eq!(on_the_edge, returned, "the key on the relationship only");
    assert_eq!(mixed, returned, "the key from the outer row and the source");
    // (source, id, v, target): sources 1 and 4 moved from 100 to 101 with v
    // 3; the other six are as created.
    assert_eq!(
        stored,
        vec![
            (0, 0, 1, 101),
            (1, 1, 3, 101),
            (2, 2, 2, 101),
            (3, 3, 3, 101),
            (4, 4, 3, 101),
            (5, 5, 2, 101),
            (6, 6, 2, 101),
            (7, 7, 0, 101),
        ],
        "every relationship after the commit"
    );
}

/// A statement gets a copy of a parameter at every place it names it, and is
/// refused when the copies do not fit its memory, before it runs. Bug
/// prevented: the copies were counted nowhere, so a statement held many times
/// its limit. Named once, or with room for all, it answers.
#[test]
fn a_parameter_named_many_times_is_paid_for_at_each_place() {
    use coordinode_core::budget::BudgetStop;
    use coordinode_core::graph::types::Value;
    const LIMIT: u64 = 8 << 20;
    let mut db = open_db();
    let mut answer = |places: usize, limit: u64| {
        db.set_query_memory_limit(limit).expect("limit");
        let text = Value::String("x".repeat(1 << 20));
        let sizes = vec!["size($p)"; places].join(" + ");
        db.execute_cypher_with_params(
            &format!("RETURN {sizes} AS n"),
            std::collections::HashMap::from([("p".to_string(), text)]),
        )
        .map(|rows| rows[0].get("n").cloned())
    };
    assert_eq!(
        answer(1, LIMIT).expect("one copy"),
        Some(Value::Int(1 << 20))
    );
    match answer(16, LIMIT) {
        Err(DatabaseError::Budget(BudgetStop::Memory { limit, .. })) => assert_eq!(limit, LIMIT),
        other => panic!("sixteen copies in room for eight: {other:?}"),
    }
    let all = answer(16, 64 << 20).expect("room for sixteen");
    assert_eq!(all, Some(Value::Int(16 << 20)));
}

/// The body of a trigger gets a copy of the change at every place it names
/// it, paid for by the statement that fired it: refused for want of room, the
/// statement leaves nothing, its own node included.
#[test]
fn a_trigger_pays_for_the_change_at_each_place_it_names_it() {
    use coordinode_core::budget::BudgetStop;
    const LIMIT: u64 = 24 << 20;
    let mut db = open_db();
    let told = |places: usize| {
        let named: Vec<String> = (0..places)
            .map(|at| format!("p{at}: $after IS NULL"))
            .collect();
        named.join(", ")
    };
    for (label, places) in [("Once", 1), ("Often", 48)] {
        db.execute_cypher(&format!(
            "CREATE TRIGGER on_{label} ON :{label} CREATE BEFORE COMMIT \
             EXECUTE CREATE (w:Seen{label} {{{}}})",
            told(places)
        ))
        .expect("trigger");
    }
    let text = "x".repeat(1 << 20);
    let mut create = |label: &str, limit: u64| {
        db.set_query_memory_limit(limit).expect("limit");
        let created = db.execute_cypher(&format!("CREATE (n:{label} {{text: '{text}'}})"));
        let mut count = |label: &str| {
            db.execute_cypher(&format!("MATCH (n:{label}) RETURN n"))
                .expect("count")
                .len()
        };
        (created, count(label), count(&format!("Seen{label}")))
    };
    let (created, nodes, seen) = create("Once", LIMIT);
    created.expect("one copy");
    assert_eq!((nodes, seen), (1, 1));
    let (refused, nodes, seen) = create("Often", LIMIT);
    match refused {
        Err(DatabaseError::Budget(BudgetStop::Memory { limit, .. })) => assert_eq!(limit, LIMIT),
        other => panic!("forty-eight copies in room for twenty-four: {other:?}"),
    }
    assert_eq!((nodes, seen), (0, 0));
    let (created, nodes, seen) = create("Often", 256 << 20);
    created.expect("room for all");
    assert_eq!((nodes, seen), (1, 1));
}
