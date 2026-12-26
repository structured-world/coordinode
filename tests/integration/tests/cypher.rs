//! CypherService gRPC integration tests.
//!
//! These tests exercise `CypherService` endpoints against a real `coordinode`
//! binary spawned in a temp directory: write-concern validation in causal
//! sessions, MATCH+SET persistence, and temporal edges end to end.
//!
//! ## Running
//!
//! ```bash
//! cargo build -p coordinode-server
//! cargo nextest run -p coordinode-integration --test cypher
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;

use coordinode_client::{CoordinodeClient, Value};
use coordinode_integration::harness::CoordinodeProcess;
use coordinode_integration::proto::common::{PropertyValue, property_value::Value as PvKind};
use coordinode_integration::proto::query::{ExecuteCypherRequest, Row};
use coordinode_integration::proto::replication::{
    Journal, ReadConcern, Readiness, WriteConcern, WriteConcernMode, write_concern::W,
};

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Execute a Cypher query and return rows as column-name → PropertyValue maps.
async fn cypher_q(proc: &CoordinodeProcess, query: &str) -> Vec<HashMap<String, PropertyValue>> {
    let mut client = proc.cypher_client().await;
    let resp = client
        .execute_cypher(ExecuteCypherRequest {
            query: query.to_string(),
            parameters: HashMap::new(),
            read_preference: 0,
            read_concern: None,
            write_concern: None,
            ..Default::default()
        })
        .await
        .expect("execute_cypher must succeed")
        .into_inner();

    let columns = resp.columns;
    resp.rows
        .into_iter()
        .map(|Row { values }| {
            columns
                .iter()
                .zip(values)
                .map(|(col, v)| (col.clone(), v))
                .collect::<HashMap<_, _>>()
        })
        .collect()
}

/// The official client on `proc`, as an application holds one: its later
/// statements see what its earlier ones did.
async fn application(proc: &CoordinodeProcess) -> CoordinodeClient {
    CoordinodeClient::builder(proc.endpoint())
        .namespace(coordinode_integration::harness::NAMESPACE)
        .build()
        .await
        .expect("connect the client")
}

/// Execute a write and return its receipt's commit time.
async fn cypher_write(proc: &CoordinodeProcess, query: &str) -> u64 {
    let mut client = proc.cypher_client().await;
    client
        .execute_cypher(ExecuteCypherRequest {
            query: query.to_string(),
            ..Default::default()
        })
        .await
        .expect("the write succeeds")
        .into_inner()
        .stats
        .and_then(|s| s.receipt)
        .expect("a write reports its receipt")
        .operation_time
}

/// [`cypher_q`] for a read that depends on the commit at `after_ts`, waited
/// for up to ten seconds.
async fn cypher_q_after(
    proc: &CoordinodeProcess,
    query: &str,
    after_ts: u64,
) -> Vec<HashMap<String, PropertyValue>> {
    let mut client = proc.cypher_client().await;
    let resp = client
        .execute_cypher(ExecuteCypherRequest {
            query: query.to_string(),
            read_concern: Some(ReadConcern {
                level: 2, // MAJORITY
                after_ts,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("the causal read succeeds")
        .into_inner();
    let columns = resp.columns;
    resp.rows
        .into_iter()
        .map(|Row { values }| {
            columns
                .iter()
                .zip(values)
                .map(|(col, v)| (col.clone(), v))
                .collect::<HashMap<_, _>>()
        })
        .collect()
}

/// Extract a string value from a row by column name.
fn str_val(row: &HashMap<String, PropertyValue>, col: &str) -> Option<String> {
    match row.get(col)?.value.as_ref()? {
        PvKind::StringValue(s) => Some(s.clone()),
        _ => None,
    }
}

/// Extract an i64 value from a row by column name. Temporal `valid_from`
/// round-trips as an Int (epoch ms) through the gRPC layer.
fn int_val(row: &HashMap<String, PropertyValue>, col: &str) -> Option<i64> {
    match row.get(col)?.value.as_ref()? {
        PvKind::IntValue(n) => Some(*n),
        _ => None,
    }
}

// ── Write-concern validation in causal sessions ───────────────────────────────

/// Causal write without write_concern is accepted end-to-end (gRPC path):
/// the default is majority with the write journaled, which is exactly what
/// a causal session requires.
///
/// Full production path:
///   gRPC client → CypherService::execute_cypher()
///     → a causal bound, is_write() == true, write_concern == None
///       → the majority default → OK
#[tokio::test]
async fn causal_write_without_concern_uses_the_majority_default() {
    let server = CoordinodeProcess::start().await;
    let mut client = server.cypher_client().await;

    let result = client
        .execute_cypher(ExecuteCypherRequest {
            query: "CREATE (n:CausalWrite {x: 1})".to_string(),
            parameters: HashMap::new(),
            read_preference: 0,
            read_concern: Some(met_causal_bound()),
            write_concern: None, // omitted → the majority default
            ..Default::default()
        })
        .await;

    assert!(
        result.is_ok(),
        "a causal write at the default write concern must be accepted, got: {:?}",
        result.err()
    );
    server.stop().await;
}

/// Causal write with `w: 1` is rejected end-to-end (gRPC path).
///
/// The leader alone is insufficient for causal sessions: the write may never
/// replicate, making its receipt a dangling dependency.
#[tokio::test]
async fn causal_write_with_w1_rejected() {
    let server = CoordinodeProcess::start().await;
    let mut client = server.cypher_client().await;

    let result = client
        .execute_cypher(ExecuteCypherRequest {
            query: "MERGE (n:CausalWrite {x: 2})".to_string(),
            parameters: HashMap::new(),
            read_preference: 0,
            read_concern: Some(met_causal_bound()),
            write_concern: Some(WriteConcern {
                w: Some(W::Acks(1)),
                journal: Journal::Journal as i32,
                timeout_ms: 0,
            }),
            ..Default::default()
        })
        .await;

    let status = result.expect_err("causal write with w:1 must be rejected");
    assert_eq!(
        status.code(),
        tonic::Code::FailedPrecondition,
        "expected FAILED_PRECONDITION, got {:?}: {}",
        status.code(),
        status.message()
    );
    server.stop().await;
}

/// Causal write with WriteConcern=MAJORITY succeeds end-to-end (gRPC path).
///
/// MAJORITY is the minimum required durability — the server accepts and
/// executes the write normally in standalone mode.
#[tokio::test]
async fn causal_write_with_majority_accepted() {
    let server = CoordinodeProcess::start().await;
    let mut client = server.cypher_client().await;

    // A causal bound puts the write through the causal write-concern gate.
    let result = client
        .execute_cypher(ExecuteCypherRequest {
            query: "CREATE (n:CausalWrite {x: 3})".to_string(),
            parameters: HashMap::new(),
            read_preference: 0,
            read_concern: Some(met_causal_bound()),
            write_concern: Some(WriteConcern {
                w: Some(W::Mode(WriteConcernMode::Majority as i32)),
                journal: Journal::Journal as i32,
                timeout_ms: 0,
            }),
            ..Default::default()
        })
        .await;

    assert!(
        result.is_ok(),
        "causal write with MAJORITY must succeed in standalone, got: {:?}",
        result.err()
    );
    server.stop().await;
}

/// A volatile journal level asked of more than the leader is refused at the
/// boundary (gRPC path): the two axes are never silently rewritten to fit
/// each other, the caller is told the combination is not honoured.
#[tokio::test]
async fn write_concern_volatile_journal_above_leader_rejected() {
    let server = CoordinodeProcess::start().await;
    let mut client = server.cypher_client().await;

    let result = client
        .execute_cypher(ExecuteCypherRequest {
            query: "CREATE (n:WcTest {x: 1})".to_string(),
            parameters: HashMap::new(),
            read_preference: 0,
            read_concern: None,
            write_concern: Some(WriteConcern {
                w: Some(W::Mode(WriteConcernMode::Majority as i32)),
                journal: Journal::Memory as i32,
                timeout_ms: 0,
            }),
            ..Default::default()
        })
        .await;

    let status = result.expect_err("w:majority with j:memory must be rejected");
    assert_eq!(
        status.code(),
        tonic::Code::InvalidArgument,
        "expected INVALID_ARGUMENT, got {:?}: {}",
        status.code(),
        status.message()
    );
    assert!(
        status.message().contains("j:memory"),
        "the message names the offending concern, got: {}",
        status.message()
    );
    server.stop().await;
}

/// Read queries in causal sessions do not require write_concern (gRPC path).
///
/// The write-concern gate is only entered for mutating statements. MATCH
/// queries bypass the gate regardless of write_concern value.
#[tokio::test]
async fn causal_read_without_majority_accepted() {
    let server = CoordinodeProcess::start().await;
    let mut client = server.cypher_client().await;

    let result = client
        .execute_cypher(ExecuteCypherRequest {
            query: "MATCH (n:CausalWrite) RETURN n".to_string(),
            parameters: HashMap::new(),
            read_preference: 0,
            read_concern: Some(met_causal_bound()),
            write_concern: None, // read-only — write_concern irrelevant
            ..Default::default()
        })
        .await;

    assert!(
        result.is_ok(),
        "causal read without write_concern must succeed, got: {:?}",
        result.err()
    );
    server.stop().await;
}

/// A majority read concern with a causal bound every member meets: a
/// timestamp no commit precedes, waiting for the first closed bound the
/// group publishes after it forms.
fn met_causal_bound() -> ReadConcern {
    ReadConcern {
        level: 2, // MAJORITY
        after_ts: 1,
        ..Default::default()
    }
}

/// Read-your-writes over the wire: a write's receipt names its commit time,
/// and a read bounded by it observes the write and reports a time no
/// earlier. Without a wait, a bound past anything committed is refused as
/// not ready rather than answered from before it.
#[tokio::test]
async fn a_causal_read_bounded_by_a_write_receipt_sees_the_write() {
    let server = CoordinodeProcess::start().await;
    let mut client = server.cypher_client().await;

    let written = client
        .execute_cypher(ExecuteCypherRequest {
            query: "CREATE (n:Ryw {v: 7})".to_string(),
            ..Default::default()
        })
        .await
        .expect("write")
        .into_inner()
        .stats
        .and_then(|s| s.receipt)
        .expect("a write reports its receipt");
    assert!(written.operation_time > 0, "{written:?}");

    let read = client
        .execute_cypher(ExecuteCypherRequest {
            query: "MATCH (n:Ryw) RETURN n.v AS v".to_string(),
            read_concern: Some(ReadConcern {
                level: 2,
                after_ts: written.operation_time,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect("read")
        .into_inner();
    assert_eq!(read.rows.len(), 1, "the read sees its session's write");
    let seen = read
        .stats
        .and_then(|s| s.receipt)
        .expect("a read reports its receipt");
    assert!(
        seen.operation_time >= written.operation_time,
        "the read's time {} is before the write it saw {}",
        seen.operation_time,
        written.operation_time
    );
    assert!(seen.position.is_none(), "a read names no log position");

    // A bound never met here: an immediate read is refused as not ready at
    // once, and an ordinary read waits out its statement time.
    let status = client
        .execute_cypher(ExecuteCypherRequest {
            query: "MATCH (n:Ryw) RETURN n.v AS v".to_string(),
            read_concern: Some(ReadConcern {
                level: 2,
                after_ts: u64::MAX,
                readiness: Readiness::Immediate as i32,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .expect_err("a bound never met here");
    assert_eq!(status.code(), tonic::Code::Unavailable, "{status:?}");
    let status = client
        .execute_cypher(ExecuteCypherRequest {
            query: "MATCH (n:Ryw) RETURN n.v AS v".to_string(),
            read_concern: Some(ReadConcern {
                level: 2,
                after_ts: u64::MAX,
                ..Default::default()
            }),
            statement_timeout_ms: Some(300),
            ..Default::default()
        })
        .await
        .expect_err("a bound never met here");
    assert_eq!(status.code(), tonic::Code::DeadlineExceeded, "{status:?}");
    server.stop().await;
}

/// The HTTP surface of ExecuteCypher keeps the readiness contract of the
/// gRPC call it serves. With a causal bound never met here: an immediate
/// read is refused as not ready at once (503, READ_NOT_READY); a read naming
/// no readiness is an ordinary one, which waits out its statement time and
/// ends with 504, QUERY_DEADLINE_EXCEEDED. A bound that is met is served.
#[tokio::test]
async fn the_http_surface_keeps_readiness_and_the_statement_time() {
    let server = CoordinodeProcess::start().await;
    let (status, body) = server.rest_request(
        "POST",
        "/v1/query/cypher",
        Some(r#"{"query":"CREATE (n:RestReady {v: 1})"}"#),
    );
    assert_eq!(status, 200, "{body}");
    let read = |read_concern: &str, timeout: &str| {
        format!(
            r#"{{"query":"MATCH (n:RestReady) RETURN n.v AS v","readConcern":{read_concern}{timeout}}}"#
        )
    };
    let never = r#""level":"READ_CONCERN_LEVEL_MAJORITY","afterTs":"18446744073709551615""#;

    let started = std::time::Instant::now();
    let (status, body) = server.rest_request(
        "POST",
        "/v1/query/cypher",
        Some(&read(
            &format!(r#"{{{never},"readiness":"READINESS_IMMEDIATE"}}"#),
            "",
        )),
    );
    assert_eq!(status, 503, "{body}");
    assert!(body.contains("READ_NOT_READY"), "{body}");
    assert!(
        started.elapsed() < std::time::Duration::from_secs(5),
        "an immediate read is refused at once"
    );

    let started = std::time::Instant::now();
    let (status, body) = server.rest_request(
        "POST",
        "/v1/query/cypher",
        Some(&read(
            &format!("{{{never}}}"),
            r#","statementTimeoutMs":"300""#,
        )),
    );
    assert_eq!(status, 504, "{body}");
    assert!(body.contains("QUERY_DEADLINE_EXCEEDED"), "{body}");
    assert!(started.elapsed() >= std::time::Duration::from_millis(300));

    let (status, body) = server.rest_request(
        "POST",
        "/v1/query/cypher",
        Some(&read(
            r#"{"level":"READ_CONCERN_LEVEL_MAJORITY","afterTs":"1","readiness":"READINESS_AWAIT"}"#,
            "",
        )),
    );
    assert_eq!(status, 200, "a met bound is served: {body}");
    assert!(body.contains("\"v\""), "{body}");
    server.stop().await;
}

// ── MATCH+SET property change must persist across query boundaries ────────────

/// Regression test: MATCH+SET must be visible in a subsequent query.
///
/// Exact reproduction of the v0.3.14/0.3.15 bug report:
///   Step 1: MERGE (p:Project {id: "x"}) SET p.status = "active"  → creates node
///   Step 2: MATCH (p:Project {id: "x"}) SET p.status = "removed" RETURN p.status → "removed" ✓
///   Step 3: MATCH (p:Project {id: "x"}) RETURN p.status → must return "removed" (bug: returned "active")
///
/// Uses NodeScan path (no B-tree index).
#[tokio::test]
async fn match_set_persists_across_queries() {
    let server = CoordinodeProcess::start().await;

    // Step 1: create node via MERGE+SET.
    cypher_q(
        &server,
        "MERGE (p:SetPersist {id: 'x'}) SET p.status = 'active'",
    )
    .await;

    // Step 2: update via MATCH+SET — must return "removed" within the same query.
    let step2 = cypher_q(
        &server,
        "MATCH (p:SetPersist {id: 'x'}) SET p.status = 'removed' RETURN p.status AS s",
    )
    .await;
    assert_eq!(step2.len(), 1, "step2 must return exactly one row");
    assert_eq!(
        str_val(&step2[0], "s").as_deref(),
        Some("removed"),
        "MATCH+SET must be visible within the same query (step 2)"
    );

    // Step 3: new query — the change must persist.
    let step3 = cypher_q(
        &server,
        "MATCH (p:SetPersist {id: 'x'}) RETURN p.status AS s",
    )
    .await;
    assert_eq!(step3.len(), 1, "step3 must return exactly one row");
    assert_eq!(
        str_val(&step3[0], "s").as_deref(),
        Some("removed"),
        "MATCH+SET must persist across query boundaries: \
         expected 'removed', got {:?}",
        str_val(&step3[0], "s")
    );
    server.stop().await;
}

// ── RETURN must not show a value when the write was not applied ───────────────

/// Regression test: RETURN must not expose a SET value that was never written.
///
/// Exact reproduction path:
///   1. CREATE a node.
///   2. In one query: MATCH (n) DELETE n SET n.status = 'ghost' RETURN n.status
///      - DELETE puts a tombstone (None) in the MVCC write buffer.
///      - SET: `ctx.mvcc_get(Partition::Node, &key)` returns None (tombstone hit).
///      - The `if let Some(bytes) = ctx.mvcc_get(...)` block is skipped → no `mvcc_put`.
///      - Bug: `out_row.insert(..., val)` at runner.rs is OUTSIDE that block → RETURN
///        shows 'ghost' even though the write was never applied to storage.
///      - Fix: `out_row.insert` must live inside the `if let Some` block.
///   3. MATCH the node → must return 0 rows (node is deleted, 'ghost' was never written).
///
/// Invariant tested: RETURN must only reflect writes that were actually committed to storage.
#[tokio::test]
async fn set_after_delete_must_not_show_unwritten_value() {
    let server = CoordinodeProcess::start().await;

    // Step 1: create node.
    cypher_q(
        &server,
        "MERGE (n:SetAfterDelete {id: 'x'}) SET n.status = 'original'",
    )
    .await;

    // Step 2: DELETE then SET in the same query.
    // DELETE puts a tombstone; SET's mvcc_get returns None → write is skipped.
    // Bug: out_row.insert still runs → RETURN shows 'ghost' (unwritten value).
    let mut client = server.cypher_client().await;
    let result = client
        .execute_cypher(ExecuteCypherRequest {
            query: "MATCH (n:SetAfterDelete {id: 'x'}) \
                    DELETE n \
                    SET n.status = 'ghost' \
                    RETURN n.status AS s"
                .to_string(),
            parameters: HashMap::new(),
            read_preference: 0,
            read_concern: None,
            write_concern: None,
            ..Default::default()
        })
        .await;

    // Either the query errors (acceptable — SET on deleted node is invalid) or it
    // succeeds but must NOT return 'ghost' in any row.
    if let Ok(resp) = result {
        let resp = resp.into_inner();
        let columns = resp.columns;
        let rows: Vec<HashMap<String, PropertyValue>> = resp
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

        for row in &rows {
            assert_ne!(
                str_val(row, "s").as_deref(),
                Some("ghost"),
                "RETURN must not show 'ghost' — SET was not applied (node was deleted)",
            );
        }
    }
    // If the query returned an error that is also acceptable: node deleted, SET invalid.

    // Step 3: node must not exist — DELETE must have been applied.
    let after = cypher_q(
        &server,
        "MATCH (n:SetAfterDelete {id: 'x'}) RETURN n.status AS s",
    )
    .await;
    assert_eq!(
        after.len(),
        0,
        "node must be gone after DELETE — expected 0 rows, got {:?}",
        after.iter().map(|r| str_val(r, "s")).collect::<Vec<_>>()
    );
    server.stop().await;
}

/// Regression test: MATCH+SET must persist when a B-tree index is present.
///
/// Same as `match_set_persists_across_queries` but with an index on :SetPersistIdx(id),
/// forcing the executor to use the IndexScan path instead of NodeScan.
/// The B-tree index write in `on_property_changed` (Partition::Idx) must not
/// interfere with the Node partition write buffered in the MVCC write buffer.
#[tokio::test]
async fn match_set_persists_with_btree_index() {
    let server = CoordinodeProcess::start().await;

    // Create a B-tree index to force the IndexScan path.
    cypher_q(
        &server,
        "CREATE INDEX idx_set_persist_id ON :SetPersistIdx(id)",
    )
    .await;

    // Step 1: create node (index entry is also created).
    cypher_q(
        &server,
        "MERGE (p:SetPersistIdx {id: 'x'}) SET p.status = 'active'",
    )
    .await;

    // Step 2: update via MATCH+SET using the index.
    let step2 = cypher_q(
        &server,
        "MATCH (p:SetPersistIdx {id: 'x'}) SET p.status = 'removed' RETURN p.status AS s",
    )
    .await;
    assert_eq!(step2.len(), 1, "step2 must return exactly one row");
    assert_eq!(
        str_val(&step2[0], "s").as_deref(),
        Some("removed"),
        "MATCH+SET (IndexScan) must be visible within the same query (step 2)"
    );

    // Step 3: new query via IndexScan — the change must persist.
    let step3 = cypher_q(
        &server,
        "MATCH (p:SetPersistIdx {id: 'x'}) RETURN p.status AS s",
    )
    .await;
    assert_eq!(step3.len(), 1, "step3 must return exactly one row");
    assert_eq!(
        str_val(&step3[0], "s").as_deref(),
        Some("removed"),
        "MATCH+SET (IndexScan) must persist across query boundaries: \
         expected 'removed', got {:?}",
        str_val(&step3[0], "s")
    );
    server.stop().await;
}

// ── Temporal edges ───────────────────────────────────────────────────────────

/// Alice WORKS_AT three companies over three time periods. Verifies the full
/// temporal stack: CREATE EDGE TYPE TEMPORAL → multi-version CREATE → version
/// fan-out on read → temporal_active_at point-in-time filtering.
#[tokio::test]
async fn temporal_edge_alice_works_at_three_companies() {
    let server = CoordinodeProcess::start().await;

    // Declare the temporal edge type.
    cypher_q(
        &server,
        "CREATE EDGE TYPE WORKS_AT TEMPORAL WITH (role: STRING, valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;

    // Create Alice and three companies.
    cypher_q(
        &server,
        "CREATE (:Person {name: 'Alice'}), (:Company {name: 'Acme'}), \
         (:Company {name: 'Google'}), (:Company {name: 'Meta'})",
    )
    .await;

    // Three temporal versions: Acme 2020-2023, Google 2023-2025, Meta 2025-∞.
    // Timestamps in epoch ms.
    let t_2020 = 1_577_836_800_000_i64; // 2020-01-01
    let t_2023_jun = 1_688_169_600_000_i64; // 2023-07-01
    let t_2025 = 1_736_899_200_000_i64; // 2025-01-15
    let t_acme_end = 1_688_083_200_000_i64; // 2023-06-30
    let t_google_end = 1_735_603_200_000_i64; // 2024-12-31 (closed at year-end)

    cypher_q(
        &server,
        &format!(
            "MATCH (a:Person {{name: 'Alice'}}), (c:Company {{name: 'Acme'}}) \
             CREATE (a)-[:WORKS_AT {{valid_from: {t_2020}, valid_to: {t_acme_end}, role: 'SWE'}}]->(c)"
        ),
    )
    .await;
    cypher_q(
        &server,
        &format!(
            "MATCH (a:Person {{name: 'Alice'}}), (c:Company {{name: 'Google'}}) \
             CREATE (a)-[:WORKS_AT {{valid_from: {t_2023_jun}, valid_to: {t_google_end}, role: 'Staff'}}]->(c)"
        ),
    )
    .await;
    cypher_q(
        &server,
        &format!(
            "MATCH (a:Person {{name: 'Alice'}}), (c:Company {{name: 'Meta'}}) \
             CREATE (a)-[:WORKS_AT {{valid_from: {t_2025}, role: 'Principal'}}]->(c)"
        ),
    )
    .await;

    // Read enumerates every version: three rows expected.
    let all = cypher_q(
        &server,
        "MATCH (a:Person {name: 'Alice'})-[r:WORKS_AT]->(c:Company) \
         RETURN c.name AS company, r.role AS role, r.valid_from AS vf",
    )
    .await;
    assert_eq!(
        all.len(),
        3,
        "temporal traversal must emit one row per version, got {}",
        all.len()
    );

    // Point-in-time: who did Alice work for on 2024-03-15? Only Google.
    let t_query = 1_710_460_800_000_i64; // 2024-03-15
    let pit = cypher_q(
        &server,
        &format!(
            "MATCH (a:Person {{name: 'Alice'}})-[r:WORKS_AT]->(c:Company) \
             WHERE temporal_active_at(r, {t_query}) \
             RETURN c.name AS company"
        ),
    )
    .await;
    assert_eq!(
        pit.len(),
        1,
        "exactly one version must be active at 2024-03-15, got {}",
        pit.len()
    );
    assert_eq!(
        str_val(&pit[0], "company").as_deref(),
        Some("Google"),
        "Alice worked at Google on 2024-03-15"
    );

    // Ensure valid_from is round-tripping through reads.
    let google_row = all
        .iter()
        .find(|r| str_val(r, "company").as_deref() == Some("Google"))
        .expect("must find Google row");
    assert_eq!(
        int_val(google_row, "vf"),
        Some(t_2023_jun),
        "valid_from must round-trip through temporal traversal"
    );
    server.stop().await;
}

/// CREATE on a TEMPORAL edge type without a `valid_from` property must fail
/// with a clear message — temporal edges have no defined version without it.
#[tokio::test]
async fn temporal_create_without_valid_from_rejected() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE FOLLOWS_T TEMPORAL WITH (valid_from: TIMESTAMP)",
    )
    .await;
    cypher_q(
        &server,
        "CREATE (:Person {name: 'X'}), (:Person {name: 'Y'})",
    )
    .await;

    // Attempt to create a temporal edge without valid_from.
    let mut client = server.cypher_client().await;
    let result = client
        .execute_cypher(ExecuteCypherRequest {
            query:
                "MATCH (a:Person {name: 'X'}), (b:Person {name: 'Y'}) CREATE (a)-[:FOLLOWS_T]->(b)"
                    .to_string(),
            parameters: HashMap::new(),
            read_preference: 0,
            read_concern: None,
            write_concern: None,
            ..Default::default()
        })
        .await;

    let status = result.expect_err("temporal CREATE without valid_from must be rejected");
    assert!(
        status.message().to_lowercase().contains("valid_from")
            || status.message().to_lowercase().contains("temporal"),
        "rejection message must mention valid_from or temporal, got: {}",
        status.message()
    );
    server.stop().await;
}

/// A temporal version can be created already-closed: provide `valid_to` at
/// write time. After that, `temporal_active_at` rejects every timestamp past
/// the close. This is the "backdated correction" pattern — required because
/// `SET r.<prop>` on edge variables is a platform-wide gap (it's a no-op for
/// every edge type, not specific to temporal), so closing an existing version
/// in-place is not yet supported.
#[tokio::test]
async fn temporal_closed_version_inactive_after_valid_to() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE EMPLOYED_AT TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(
        &server,
        "CREATE (:Person {name: 'Sam'}), (:Company {name: 'Initech'})",
    )
    .await;

    let t_start = 1_577_836_800_000_i64; // 2020-01-01
    let t_close = 1_704_067_200_000_i64; // 2024-01-01
    let t_query_before = 1_640_995_200_000_i64; // 2022-01-01
    let t_query_after = 1_735_689_600_000_i64; // 2025-01-01

    cypher_q(
        &server,
        &format!(
            "MATCH (a:Person {{name: 'Sam'}}), (c:Company {{name: 'Initech'}}) \
             CREATE (a)-[:EMPLOYED_AT {{valid_from: {t_start}, valid_to: {t_close}}}]->(c)"
        ),
    )
    .await;

    // Active before the close timestamp.
    let active = cypher_q(
        &server,
        &format!(
            "MATCH (a:Person {{name: 'Sam'}})-[r:EMPLOYED_AT]->(c:Company) \
             WHERE temporal_active_at(r, {t_query_before}) RETURN c.name AS company"
        ),
    )
    .await;
    assert_eq!(active.len(), 1, "must be active before close");

    // Inactive after the close timestamp.
    let inactive = cypher_q(
        &server,
        &format!(
            "MATCH (a:Person {{name: 'Sam'}})-[r:EMPLOYED_AT]->(c:Company) \
             WHERE temporal_active_at(r, {t_query_after}) RETURN c.name AS company"
        ),
    )
    .await;
    assert!(
        inactive.is_empty(),
        "must NOT be active after close, got {} rows",
        inactive.len()
    );
    server.stop().await;
}

/// `temporal_overlaps(r, t0, t1)` returns versions whose validity interval
/// overlaps `[t0, t1)`. Three versions on the same pair: only the ones whose
/// validity touches the query window are returned.
#[tokio::test]
async fn temporal_overlaps_filters_by_window() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE LEASED TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(
        &server,
        "CREATE (:Tenant {name: 'T'}), (:Building {name: 'B'})",
    )
    .await;

    // Three leases: [100,200), [200,300), [300,400).
    for (vf, vt) in [(100_i64, 200_i64), (200, 300), (300, 400)] {
        cypher_q(
            &server,
            &format!(
                "MATCH (a:Tenant {{name: 'T'}}), (b:Building {{name: 'B'}}) \
                 CREATE (a)-[:LEASED {{valid_from: {vf}, valid_to: {vt}}}]->(b)"
            ),
        )
        .await;
    }

    // Window [150, 250) overlaps the first two, not the third.
    let rows = cypher_q(
        &server,
        "MATCH (a:Tenant {name: 'T'})-[r:LEASED]->(b:Building) \
         WHERE temporal_overlaps(r, 150, 250) \
         RETURN r.valid_from AS vf",
    )
    .await;
    assert_eq!(
        rows.len(),
        2,
        "exactly two versions must overlap [150, 250), got {}",
        rows.len()
    );
    let mut vfs: Vec<i64> = rows.iter().filter_map(|r| int_val(r, "vf")).collect();
    vfs.sort();
    assert_eq!(
        vfs,
        vec![100, 200],
        "overlapping versions are valid_from=100 and 200"
    );
    server.stop().await;
}

/// SET r.valid_to closes the matched temporal version in place. The row
/// remains in the graph and answers true to temporal_active_at before the
/// close time, false after.
#[tokio::test]
async fn temporal_set_valid_to_soft_closes_version() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE EMPLOYED_AT TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(
        &server,
        "CREATE (:Person {name: 'Sam'}), (:Company {name: 'Initech'})",
    )
    .await;

    let t_start = 1_577_836_800_000_i64; // 2020-01-01
    let t_close = 1_704_067_200_000_i64; // 2024-01-01
    let t_query_before = 1_640_995_200_000_i64; // 2022-01-01
    let t_query_after = 1_735_689_600_000_i64; // 2025-01-01

    cypher_q(
        &server,
        &format!(
            "MATCH (a:Person {{name: 'Sam'}}), (c:Company {{name: 'Initech'}}) \
             CREATE (a)-[:EMPLOYED_AT {{valid_from: {t_start}}}]->(c)"
        ),
    )
    .await;

    cypher_q(
        &server,
        &format!(
            "MATCH (:Person {{name: 'Sam'}})-[r:EMPLOYED_AT]->(:Company {{name: 'Initech'}}) \
             SET r.valid_to = {t_close}"
        ),
    )
    .await;

    // Soft-close keeps the version visible to plain MATCH.
    let still_there = cypher_q(
        &server,
        "MATCH (a:Person {name: 'Sam'})-[r:EMPLOYED_AT]->(c:Company) RETURN c.name AS company",
    )
    .await;
    assert_eq!(still_there.len(), 1, "soft-close must NOT remove the row");

    // Active before close.
    let active = cypher_q(
        &server,
        &format!(
            "MATCH (a:Person {{name: 'Sam'}})-[r:EMPLOYED_AT]->(c:Company) \
             WHERE temporal_active_at(r, {t_query_before}) RETURN c.name AS company"
        ),
    )
    .await;
    assert_eq!(active.len(), 1, "must be active before close");

    // Inactive after close.
    let inactive = cypher_q(
        &server,
        &format!(
            "MATCH (a:Person {{name: 'Sam'}})-[r:EMPLOYED_AT]->(c:Company) \
             WHERE temporal_active_at(r, {t_query_after}) RETURN c.name AS company"
        ),
    )
    .await;
    assert!(
        inactive.is_empty(),
        "must NOT be active after close, got {} rows",
        inactive.len()
    );
    server.stop().await;
}

/// DELETE r on a temporal edge is a hard delete: every version of the
/// matched (src, tgt) pair vanishes and adj-posting is cleared.
#[tokio::test]
async fn temporal_delete_removes_all_versions() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE ASSIGNED TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(
        &server,
        "CREATE (:Person {name: 'Pat'}), (:Project {name: 'Apollo'})",
    )
    .await;

    for (vf, vt) in [(1_000_i64, 2_000_i64), (2_000, 3_000), (3_000, 4_000)] {
        cypher_q(
            &server,
            &format!(
                "MATCH (a:Person {{name: 'Pat'}}), (p:Project {{name: 'Apollo'}}) \
                 CREATE (a)-[:ASSIGNED {{valid_from: {vf}, valid_to: {vt}}}]->(p)"
            ),
        )
        .await;
    }

    let before = cypher_q(
        &server,
        "MATCH (a:Person {name: 'Pat'})-[r:ASSIGNED]->(p:Project) RETURN p.name AS project",
    )
    .await;
    assert_eq!(before.len(), 3, "three versions before DELETE");

    cypher_q(
        &server,
        "MATCH (a:Person {name: 'Pat'})-[r:ASSIGNED]->(p:Project {name: 'Apollo'}) DELETE r",
    )
    .await;

    let after = cypher_q(
        &server,
        "MATCH (a:Person {name: 'Pat'})-[r:ASSIGNED]->(p:Project) RETURN p.name AS project",
    )
    .await;
    assert!(
        after.is_empty(),
        "DELETE on temporal edge must remove every version, got {} rows",
        after.len()
    );
    server.stop().await;
}

/// SET r.<prop> on a non-temporal edge updates the single edgeprop entry.
/// Baseline test: this MUST work for any edge type, not only temporal ones.
#[tokio::test]
async fn set_on_non_temporal_edge_property() {
    let server = CoordinodeProcess::start().await;
    cypher_q(&server, "CREATE (:User {id: 'u1'}), (:User {id: 'u2'})").await;
    cypher_q(
        &server,
        "MATCH (a:User {id: 'u1'}), (b:User {id: 'u2'}) CREATE (a)-[:LIKES {weight: 1.0}]->(b)",
    )
    .await;

    cypher_q(
        &server,
        "MATCH (a:User {id: 'u1'})-[r:LIKES]->(b:User {id: 'u2'}) SET r.weight = 5.5",
    )
    .await;

    let rows = cypher_q(
        &server,
        "MATCH (a:User {id: 'u1'})-[r:LIKES]->(b:User {id: 'u2'}) RETURN r.weight AS w",
    )
    .await;
    assert_eq!(rows.len(), 1);
    let weight = rows[0]
        .get("w")
        .and_then(|pv| pv.value.as_ref())
        .and_then(|kind| match kind {
            PvKind::FloatValue(f) => Some(*f),
            _ => None,
        });
    assert_eq!(weight, Some(5.5), "SET on edge property must update value");
    server.stop().await;
}

/// SET r.valid_to = NULL re-opens a closed temporal version: the row goes back
/// to being active for all timestamps >= valid_from. Mirror of soft-close.
#[tokio::test]
async fn temporal_set_valid_to_null_reopens_version() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE HOLDS TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(
        &server,
        "CREATE (:Person {name: 'Q'}), (:Asset {name: 'A'})",
    )
    .await;

    let t_start = 1_577_836_800_000_i64; // 2020-01-01
    let t_close = 1_704_067_200_000_i64; // 2024-01-01
    let t_query_after = 1_735_689_600_000_i64; // 2025-01-01

    cypher_q(
        &server,
        &format!(
            "MATCH (a:Person {{name: 'Q'}}), (x:Asset {{name: 'A'}}) \
             CREATE (a)-[:HOLDS {{valid_from: {t_start}, valid_to: {t_close}}}]->(x)"
        ),
    )
    .await;

    // Confirm closed.
    let closed = cypher_q(
        &server,
        &format!(
            "MATCH (a:Person {{name: 'Q'}})-[r:HOLDS]->(x:Asset) \
             WHERE temporal_active_at(r, {t_query_after}) RETURN x.name AS asset"
        ),
    )
    .await;
    assert!(closed.is_empty(), "must be closed before re-open");

    // Re-open: SET valid_to = NULL.
    cypher_q(
        &server,
        "MATCH (:Person {name: 'Q'})-[r:HOLDS]->(:Asset {name: 'A'}) SET r.valid_to = null",
    )
    .await;

    let reopened = cypher_q(
        &server,
        &format!(
            "MATCH (a:Person {{name: 'Q'}})-[r:HOLDS]->(x:Asset) \
             WHERE temporal_active_at(r, {t_query_after}) RETURN x.name AS asset"
        ),
    )
    .await;
    assert_eq!(
        reopened.len(),
        1,
        "after SET valid_to=null version must be active again, got {} rows",
        reopened.len()
    );
    server.stop().await;
}

/// SET r.valid_from on a temporal edge is rejected with a clear message —
/// valid_from is part of the storage key and cannot be mutated in place.
#[tokio::test]
async fn temporal_set_valid_from_rejected() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE PHASED TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(
        &server,
        "CREATE (:Stage {name: 'S'}), (:Project {name: 'P'})",
    )
    .await;
    cypher_q(
        &server,
        "MATCH (a:Stage {name: 'S'}), (p:Project {name: 'P'}) \
         CREATE (a)-[:PHASED {valid_from: 1000}]->(p)",
    )
    .await;

    let mut client = server.cypher_client().await;
    let result = client
        .execute_cypher(ExecuteCypherRequest {
            query: "MATCH (:Stage)-[r:PHASED]->(:Project) SET r.valid_from = 2000".to_string(),
            parameters: HashMap::new(),
            read_preference: 0,
            read_concern: None,
            write_concern: None,
            ..Default::default()
        })
        .await;
    let status = result.expect_err("SET r.valid_from must be rejected on temporal edges");
    assert!(
        status.message().contains("valid_from"),
        "rejection must mention valid_from, got: {}",
        status.message()
    );
    server.stop().await;
}

/// Temporal CREATE with valid_to <= valid_from is rejected.
#[tokio::test]
async fn temporal_invalid_interval_rejected() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE TIMED TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(&server, "CREATE (:A {n:1}), (:B {n:2})").await;

    let mut client = server.cypher_client().await;
    let result = client
        .execute_cypher(ExecuteCypherRequest {
            query: "MATCH (a:A), (b:B) CREATE (a)-[:TIMED {valid_from: 200, valid_to: 100}]->(b)"
                .to_string(),
            parameters: HashMap::new(),
            read_preference: 0,
            read_concern: None,
            write_concern: None,
            ..Default::default()
        })
        .await;
    let status = result.expect_err("inverted interval must be rejected");
    assert!(
        status.message().contains("valid_to") || status.message().contains("valid_from"),
        "rejection must mention timestamps, got: {}",
        status.message()
    );
    server.stop().await;
}

/// DETACH DELETE on a node with temporal edges removes every version of every
/// temporal edge connected to that node — no orphan EdgeProp entries.
#[tokio::test]
async fn detach_delete_cascades_temporal_versions() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE LEASE TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(&server, "CREATE (:Tenant {name: 'X'}), (:Unit {name: 'U'})").await;
    for (vf, vt) in [(1_i64, 100_i64), (100, 200), (200, 300)] {
        cypher_q(
            &server,
            &format!(
                "MATCH (a:Tenant {{name: 'X'}}), (u:Unit {{name: 'U'}}) \
                 CREATE (a)-[:LEASE {{valid_from: {vf}, valid_to: {vt}}}]->(u)"
            ),
        )
        .await;
    }

    // Verify all 3 versions present.
    let before = cypher_q(
        &server,
        "MATCH (a:Tenant)-[r:LEASE]->(u:Unit) RETURN r.valid_from AS vf",
    )
    .await;
    assert_eq!(before.len(), 3);

    // DETACH DELETE the tenant — must cascade through every version.
    cypher_q(&server, "MATCH (a:Tenant {name: 'X'}) DETACH DELETE a").await;

    let after = cypher_q(
        &server,
        "MATCH (a:Tenant)-[r:LEASE]->(u:Unit) RETURN r.valid_from AS vf",
    )
    .await;
    assert!(
        after.is_empty(),
        "DETACH DELETE must remove every temporal version, got {} survivors",
        after.len()
    );
    server.stop().await;
}

/// MERGE on a temporal edge type is rejected with a clear message pointing to
/// CREATE — multi-version semantics don't fit MERGE's match-or-create model.
#[tokio::test]
async fn temporal_merge_rejected() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE MERGE_T TEMPORAL WITH (valid_from: TIMESTAMP)",
    )
    .await;
    cypher_q(&server, "CREATE (:A {n: 1}), (:B {n: 2})").await;

    let mut client = server.cypher_client().await;
    let result = client
        .execute_cypher(ExecuteCypherRequest {
            query: "MATCH (a:A), (b:B) MERGE (a)-[r:MERGE_T {valid_from: 100}]->(b)".to_string(),
            parameters: HashMap::new(),
            read_preference: 0,
            read_concern: None,
            write_concern: None,
            ..Default::default()
        })
        .await;
    let status = result.expect_err("MERGE on temporal edge type must be rejected");
    assert!(
        status.message().to_lowercase().contains("temporal")
            && status.message().to_lowercase().contains("merge"),
        "rejection must mention temporal + merge, got: {}",
        status.message()
    );
    server.stop().await;
}

/// temporal_overlaps with bound parameter still pushes down (after substitution).
#[tokio::test]
async fn temporal_overlaps_with_parameters() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE WINDOWED TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(&server, "CREATE (:S {n: 1}), (:T {n: 2})").await;
    for (vf, vt) in [(100_i64, 200_i64), (200, 300), (300, 400)] {
        cypher_q(
            &server,
            &format!(
                "MATCH (s:S), (t:T) CREATE (s)-[:WINDOWED {{valid_from: {vf}, valid_to: {vt}}}]->(t)"
            ),
        )
        .await;
    }

    let mut client = server.cypher_client().await;
    let mut params = HashMap::new();
    params.insert(
        "t0".to_string(),
        PropertyValue {
            value: Some(PvKind::IntValue(150)),
        },
    );
    params.insert(
        "t1".to_string(),
        PropertyValue {
            value: Some(PvKind::IntValue(250)),
        },
    );
    let resp = client
        .execute_cypher(ExecuteCypherRequest {
            query: "MATCH (s:S)-[r:WINDOWED]->(t:T) \
                    WHERE temporal_overlaps(r, $t0, $t1) \
                    RETURN r.valid_from AS vf"
                .to_string(),
            parameters: params,
            read_preference: 0,
            read_concern: None,
            write_concern: None,
            ..Default::default()
        })
        .await
        .expect("query must succeed")
        .into_inner();
    assert_eq!(
        resp.rows.len(),
        2,
        "parameter-bound temporal_overlaps must return the two overlapping versions"
    );
    server.stop().await;
}

/// A temporal relationship from a node to itself keeps each version it was
/// given: both creates find the node, and a read lists both versions. Each
/// statement depends on the one before, so one client runs them all.
#[tokio::test]
async fn temporal_self_loop() {
    let server = CoordinodeProcess::start().await;
    // The client ends before the server is stopped.
    {
        let mut client = application(&server).await;
        for setup in [
            "CREATE EDGE TYPE FOLLOWS_SELF TEMPORAL WITH (valid_from: TIMESTAMP)",
            "CREATE (:Node {id: 'n1'})",
        ] {
            client.execute_cypher(setup).await.expect(setup);
        }
        for valid_from in [1000, 2000] {
            let created = client
                .execute_cypher(format!(
                    "MATCH (a:Node {{id: 'n1'}}), (b:Node {{id: 'n1'}}) \
                     CREATE (a)-[r:FOLLOWS_SELF {{valid_from: {valid_from}}}]->(b) \
                     RETURN a.id AS id"
                ))
                .await
                .expect("create a version");
            assert_eq!(created.len(), 1, "version {valid_from}: the node is found");
        }

        let rows = client
            .execute_cypher(
                "MATCH (a:Node {id: 'n1'})-[r:FOLLOWS_SELF]->(b:Node) \
                 RETURN r.valid_from AS vf ORDER BY vf",
            )
            .await
            .expect("read the versions");
        let versions: Vec<_> = rows.iter().map(|row| row["vf"].clone()).collect();
        assert_eq!(
            versions,
            [Value::Int(1000), Value::Int(2000)],
            "a self-loop lists both versions"
        );
    }
    server.stop().await;
}

/// Calling `temporal_active_at` on a non-temporal edge returns false rather
/// than erroring — the row has no `r.valid_from`, function gracefully fails.
#[tokio::test]
async fn temporal_active_at_on_non_temporal_edge_returns_false() {
    let server = CoordinodeProcess::start().await;
    cypher_q(&server, "CREATE (:U {id: 'a'}), (:U {id: 'b'})").await;
    cypher_q(
        &server,
        "MATCH (a:U {id: 'a'}), (b:U {id: 'b'}) CREATE (a)-[:LINKS {weight: 1}]->(b)",
    )
    .await;

    let rows = cypher_q(
        &server,
        "MATCH (a:U)-[r:LINKS]->(b:U) WHERE temporal_active_at(r, 100) RETURN b.id AS id",
    )
    .await;
    assert!(
        rows.is_empty(),
        "temporal_active_at on non-temporal edge must filter out the row, got {} rows",
        rows.len()
    );
    server.stop().await;
}

/// Two overlapping open versions on the same pair: engine accepts; reads
/// return both; `temporal_active_at` returns both as active.
#[tokio::test]
async fn temporal_overlapping_open_versions_engine_permissive() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE OPEN_T TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(&server, "CREATE (:X {n: 1}), (:Y {n: 2})").await;
    cypher_q(
        &server,
        "MATCH (x:X), (y:Y) CREATE (x)-[:OPEN_T {valid_from: 100}]->(y)",
    )
    .await;
    cypher_q(
        &server,
        "MATCH (x:X), (y:Y) CREATE (x)-[:OPEN_T {valid_from: 200}]->(y)",
    )
    .await;

    let rows = cypher_q(
        &server,
        "MATCH (x:X)-[r:OPEN_T]->(y:Y) WHERE temporal_active_at(r, 250) RETURN r.valid_from AS vf",
    )
    .await;
    assert_eq!(
        rows.len(),
        2,
        "two open versions both match temporal_active_at — engine is permissive"
    );
    server.stop().await;
}

/// MATCH without binding the relationship variable must NOT fan out across
/// versions: the result is per-pair existence, not per-version multiplicity.
#[tokio::test]
async fn temporal_match_without_edge_variable_does_not_fan_out() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE LINKED TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(&server, "CREATE (:Src {n: 1}), (:Dst {n: 2})").await;
    for (vf, vt) in [(1_i64, 2_i64), (2, 3), (3, 4)] {
        cypher_q(
            &server,
            &format!(
                "MATCH (s:Src), (d:Dst) CREATE (s)-[:LINKED {{valid_from: {vf}, valid_to: {vt}}}]->(d)"
            ),
        )
        .await;
    }

    // With edge variable → 3 rows (one per version).
    let with_r = cypher_q(&server, "MATCH (s:Src)-[r:LINKED]->(d:Dst) RETURN d.n AS n").await;
    assert_eq!(with_r.len(), 3, "with edge variable must fan out");

    // Without edge variable → 1 row (pair existence).
    let without_r = cypher_q(&server, "MATCH (s:Src)-[:LINKED]->(d:Dst) RETURN d.n AS n").await;
    assert_eq!(
        without_r.len(),
        1,
        "without edge variable must NOT fan out, got {} rows",
        without_r.len()
    );
    server.stop().await;
}

/// Wildcard relationship pattern `MATCH (a)-[r]-(b)` traverses every registered
/// edge type. With a mix of temporal and non-temporal types the fan-out must
/// behave correctly per type: temporal yields one row per version, non-temporal
/// yields one row per pair.
#[tokio::test]
async fn wildcard_mixed_temporal_and_non_temporal() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE WORK TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(&server, "CREATE (:P {n: 1}), (:C {n: 2})").await;
    cypher_q(
        &server,
        "MATCH (p:P), (c:C) CREATE (p)-[:WORK {valid_from: 100}]->(c)",
    )
    .await;
    cypher_q(
        &server,
        "MATCH (p:P), (c:C) CREATE (p)-[:WORK {valid_from: 200}]->(c)",
    )
    .await;
    // Non-temporal edge on same pair.
    cypher_q(
        &server,
        "MATCH (p:P), (c:C) CREATE (p)-[:KNOWS {since: 999}]->(c)",
    )
    .await;

    let rows = cypher_q(&server, "MATCH (p:P)-[r]->(c:C) RETURN r AS type_marker").await;
    // 2 WORK versions + 1 KNOWS = 3.
    assert_eq!(
        rows.len(),
        3,
        "wildcard must fan out per-version for temporal and once per pair for non-temporal, got {}",
        rows.len()
    );
    server.stop().await;
}

/// Backward traversal `(a)<-[r:T]-(b)` enumerates temporal versions like the
/// forward direction.
#[tokio::test]
async fn temporal_backward_traversal() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE OWNED TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(&server, "CREATE (:Owner {n: 'O'}), (:Asset {n: 'A'})").await;
    for vf in [100_i64, 200, 300] {
        cypher_q(
            &server,
            &format!("MATCH (o:Owner), (a:Asset) CREATE (o)-[:OWNED {{valid_from: {vf}}}]->(a)"),
        )
        .await;
    }

    let rows = cypher_q(
        &server,
        "MATCH (a:Asset)<-[r:OWNED]-(o:Owner) RETURN r.valid_from AS vf",
    )
    .await;
    assert_eq!(
        rows.len(),
        3,
        "backward traversal must enumerate all versions, got {}",
        rows.len()
    );
    server.stop().await;
}

/// Two temporal traversals in one query, each with their own time predicate.
/// Push-down may or may not lift; correctness must hold regardless.
#[tokio::test]
async fn multiple_temporal_traversals() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE EMP TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE IN_GROUP TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(
        &server,
        "CREATE (:Person {n: 'p'}), (:Company {n: 'c'}), (:Group {n: 'g'})",
    )
    .await;
    cypher_q(
        &server,
        "MATCH (p:Person), (c:Company) CREATE (p)-[:EMP {valid_from: 100, valid_to: 500}]->(c)",
    )
    .await;
    cypher_q(
        &server,
        "MATCH (c:Company), (g:Group) CREATE (c)-[:IN_GROUP {valid_from: 200, valid_to: 600}]->(g)",
    )
    .await;

    let rows = cypher_q(
        &server,
        "MATCH (p:Person)-[r1:EMP]->(c:Company)-[r2:IN_GROUP]->(g:Group) \
         WHERE temporal_active_at(r1, 300) AND temporal_active_at(r2, 300) \
         RETURN g.n AS group_name",
    )
    .await;
    assert_eq!(rows.len(), 1, "both temporal predicates must apply");
    server.stop().await;
}

/// SET multiple properties in a single SET clause on a temporal edge.
#[tokio::test]
async fn temporal_set_multi_property() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE PHASE TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP, tag: STRING)",
    )
    .await;
    cypher_q(&server, "CREATE (:Stage {n: 'A'}), (:Project {n: 'B'})").await;
    cypher_q(
        &server,
        "MATCH (s:Stage), (p:Project) CREATE (s)-[:PHASE {valid_from: 100, tag: 'init'}]->(p)",
    )
    .await;

    cypher_q(
        &server,
        "MATCH (:Stage)-[r:PHASE]->(:Project) SET r.valid_to = 200, r.tag = 'done'",
    )
    .await;

    let rows = cypher_q(
        &server,
        "MATCH (s:Stage)-[r:PHASE]->(p:Project) RETURN r.valid_to AS vt, r.tag AS lab",
    )
    .await;
    assert_eq!(rows.len(), 1);
    assert_eq!(int_val(&rows[0], "vt"), Some(200));
    assert_eq!(str_val(&rows[0], "lab").as_deref(), Some("done"));
    server.stop().await;
}

/// Compound predicate `temporal_active_at(r, T) AND other_filter`: planner
/// doesn't lift it (chain isn't a direct FunctionCall) but execution must
/// still produce the correct result via the row-level Filter.
#[tokio::test]
async fn temporal_predicate_in_and_chain() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE ENG TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP, role: STRING)",
    )
    .await;
    cypher_q(
        &server,
        "CREATE (:Dev {n: 'd1'}), (:Repo {n: 'r1'}), (:Repo {n: 'r2'})",
    )
    .await;
    cypher_q(
        &server,
        "MATCH (d:Dev), (r:Repo {n: 'r1'}) CREATE (d)-[:ENG {valid_from: 100, role: 'maintainer'}]->(r)",
    )
    .await;
    cypher_q(
        &server,
        "MATCH (d:Dev), (r:Repo {n: 'r2'}) CREATE (d)-[:ENG {valid_from: 100, role: 'contributor'}]->(r)",
    )
    .await;

    let rows = cypher_q(
        &server,
        "MATCH (d:Dev)-[r:ENG]->(p:Repo) \
         WHERE temporal_active_at(r, 200) AND r.role = 'maintainer' \
         RETURN p.n AS repo",
    )
    .await;
    assert_eq!(
        rows.len(),
        1,
        "AND-chain must combine temporal + property predicates"
    );
    assert_eq!(str_val(&rows[0], "repo").as_deref(), Some("r1"));
    server.stop().await;
}

/// temporal_active_at(r, NULL) returns false rather than erroring.
#[tokio::test]
async fn temporal_active_at_with_null_returns_false() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE NTEST TEMPORAL WITH (valid_from: TIMESTAMP)",
    )
    .await;
    cypher_q(&server, "CREATE (:A), (:B)").await;
    cypher_q(
        &server,
        "MATCH (a:A), (b:B) CREATE (a)-[:NTEST {valid_from: 100}]->(b)",
    )
    .await;

    let rows = cypher_q(
        &server,
        "MATCH (a:A)-[r:NTEST]->(b:B) WHERE temporal_active_at(r, null) RETURN b",
    )
    .await;
    assert!(rows.is_empty(), "NULL timestamp must filter out everything");
    server.stop().await;
}

/// Duplicate CREATE on the exact same `(src, tgt, valid_from)`: the second
/// write overwrites the first (engine permissive, value-blob "last wins").
/// Documented as overwrite semantics, not a duplicate-key violation.
#[tokio::test]
async fn temporal_duplicate_valid_from_overwrites() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE DUP TEMPORAL WITH (valid_from: TIMESTAMP, tag: STRING)",
    )
    .await;
    cypher_q(&server, "CREATE (:X {n: 1}), (:Y {n: 2})").await;
    cypher_q(
        &server,
        "MATCH (x:X), (y:Y) CREATE (x)-[:DUP {valid_from: 100, tag: 'first'}]->(y)",
    )
    .await;
    cypher_q(
        &server,
        "MATCH (x:X), (y:Y) CREATE (x)-[:DUP {valid_from: 100, tag: 'second'}]->(y)",
    )
    .await;

    let rows = cypher_q(&server, "MATCH (x:X)-[r:DUP]->(y:Y) RETURN r.tag AS lab").await;
    assert_eq!(
        rows.len(),
        1,
        "duplicate (src,tgt,vf) collapses to one entry"
    );
    assert_eq!(
        str_val(&rows[0], "lab").as_deref(),
        Some("second"),
        "second write wins on duplicate key"
    );
    server.stop().await;
}

/// Negative valid_from (pre-epoch) round-trips and orders correctly.
#[tokio::test]
async fn temporal_negative_valid_from_works() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE HIST TEMPORAL WITH (valid_from: TIMESTAMP)",
    )
    .await;
    cypher_q(&server, "CREATE (:E {n: 1}), (:F {n: 2})").await;

    for vf in [-1_000_i64, 0, 1_000] {
        cypher_q(
            &server,
            &format!("MATCH (e:E), (f:F) CREATE (e)-[:HIST {{valid_from: {vf}}}]->(f)"),
        )
        .await;
    }

    let rows = cypher_q(
        &server,
        "MATCH (e:E)-[r:HIST]->(f:F) RETURN r.valid_from AS vf",
    )
    .await;
    assert_eq!(
        rows.len(),
        3,
        "negative, zero, and positive valid_from all stored"
    );
    let mut vfs: Vec<i64> = rows.iter().filter_map(|r| int_val(r, "vf")).collect();
    vfs.sort();
    assert_eq!(vfs, vec![-1_000, 0, 1_000]);
    server.stop().await;
}

/// Temporal edges survive process restart (graceful kill + respawn against
/// same data directory).
#[tokio::test]
async fn temporal_survives_restart() {
    let mut server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE PERSIST TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP, role: STRING)",
    )
    .await;
    cypher_q(&server, "CREATE (:U {id: 'u1'}), (:R {id: 'r1'})").await;
    cypher_q(
        &server,
        "MATCH (u:U), (r:R) CREATE (u)-[:PERSIST {valid_from: 100, valid_to: 200, role: 'A'}]->(r)",
    )
    .await;
    cypher_q(
        &server,
        "MATCH (u:U), (r:R) CREATE (u)-[:PERSIST {valid_from: 200, role: 'B'}]->(r)",
    )
    .await;

    server = server.restart().await;

    let rows = cypher_q(
        &server,
        "MATCH (u:U)-[r:PERSIST]->(x:R) RETURN r.valid_from AS vf, r.role AS role",
    )
    .await;
    assert_eq!(
        rows.len(),
        2,
        "both temporal versions must survive a restart, got {}",
        rows.len()
    );

    // Point-in-time on restored data.
    let at_150 = cypher_q(
        &server,
        "MATCH (u:U)-[r:PERSIST]->(x:R) WHERE temporal_active_at(r, 150) RETURN r.role AS role",
    )
    .await;
    assert_eq!(at_150.len(), 1);
    assert_eq!(str_val(&at_150[0], "role").as_deref(), Some("A"));

    let at_250 = cypher_q(
        &server,
        "MATCH (u:U)-[r:PERSIST]->(x:R) WHERE temporal_active_at(r, 250) RETURN r.role AS role",
    )
    .await;
    assert_eq!(at_250.len(), 1);
    assert_eq!(str_val(&at_250[0], "role").as_deref(), Some("B"));
    server.stop().await;
}

/// i64::MAX and far-future valid_from values round-trip through the sortable
/// encoding without overflow. Upper-bound key uses `saturating_add(1)` so the
/// extreme case doesn't wrap.
#[tokio::test]
async fn temporal_boundary_valid_from() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE BOUND TEMPORAL WITH (valid_from: TIMESTAMP)",
    )
    .await;
    cypher_q(&server, "CREATE (:M {n: 1}), (:N {n: 2})").await;

    let big = i64::MAX - 1;
    cypher_q(
        &server,
        &format!("MATCH (a:M), (b:N) CREATE (a)-[:BOUND {{valid_from: {big}}}]->(b)"),
    )
    .await;
    cypher_q(
        &server,
        "MATCH (a:M), (b:N) CREATE (a)-[:BOUND {valid_from: 0}]->(b)",
    )
    .await;

    let rows = cypher_q(
        &server,
        "MATCH (a:M)-[r:BOUND]->(b:N) RETURN r.valid_from AS vf",
    )
    .await;
    assert_eq!(rows.len(), 2);
    let mut vfs: Vec<i64> = rows.iter().filter_map(|r| int_val(r, "vf")).collect();
    vfs.sort();
    assert_eq!(vfs, vec![0, big], "boundary values survive round-trip");
    server.stop().await;
}

/// temporal_overlaps with an inverted window (t0 > t1) yields no matches —
/// no version's interval can overlap an empty window.
#[tokio::test]
async fn temporal_overlaps_inverted_window_returns_empty() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE INV TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(&server, "CREATE (:A), (:B)").await;
    cypher_q(
        &server,
        "MATCH (a:A), (b:B) CREATE (a)-[:INV {valid_from: 100, valid_to: 200}]->(b)",
    )
    .await;

    let rows = cypher_q(
        &server,
        "MATCH (a:A)-[r:INV]->(b:B) WHERE temporal_overlaps(r, 500, 100) RETURN b",
    )
    .await;
    assert!(rows.is_empty(), "inverted window must produce no matches");
    server.stop().await;
}

/// AS OF TIMESTAMP + temporal_active_at: transaction-time snapshot first, then
/// valid-time filter. After deleting all versions, AS OF still surfaces the
/// pre-delete state, and temporal_active_at on that historical state works.
#[tokio::test]
async fn as_of_timestamp_composes_with_temporal_active_at() {
    let server = CoordinodeProcess::start().await;
    cypher_q(
        &server,
        "CREATE EDGE TYPE BITEMP TEMPORAL WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP)",
    )
    .await;
    cypher_q(&server, "CREATE (:P {n: 'p'}), (:Q {n: 'q'})").await;
    let now_us = cypher_write(
        &server,
        "MATCH (p:P), (q:Q) CREATE (p)-[:BITEMP {valid_from: 100, valid_to: 200}]->(q)",
    )
    .await;

    // Read transaction-time AS OF the last write (the current state) +
    // valid-time filter. The version is closed by valid_to=200, so a query
    // at valid time 300 must return nothing. The named time is answered once
    // every commit at or below it is applied; the read waits for that by
    // carrying the write as its causal bound.
    let inactive_at_300 = cypher_q_after(
        &server,
        &format!(
            "AS OF TIMESTAMP {now_us} \
             MATCH (p:P)-[r:BITEMP]->(q:Q) \
             WHERE temporal_active_at(r, 300) RETURN q.n"
        ),
        now_us,
    )
    .await;
    assert!(
        inactive_at_300.is_empty(),
        "AS OF (current snapshot) + temporal_active_at(300) on closed version must be empty"
    );

    let active_at_150 = cypher_q_after(
        &server,
        &format!(
            "AS OF TIMESTAMP {now_us} \
             MATCH (p:P)-[r:BITEMP]->(q:Q) \
             WHERE temporal_active_at(r, 150) RETURN q.n"
        ),
        now_us,
    )
    .await;
    assert_eq!(
        active_at_150.len(),
        1,
        "AS OF (current snapshot) + temporal_active_at(150) must surface the version"
    );
    server.stop().await;
}
