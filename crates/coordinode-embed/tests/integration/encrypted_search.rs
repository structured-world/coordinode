//! Integration tests: SSE encrypted search via Cypher.
//!
//! Tests CREATE/DROP ENCRYPTED INDEX DDL and encrypted_match() function
//! through the full Cypher pipeline: parse → plan → execute.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;
use coordinode_search::encrypted::{EncryptedIndex, KeyPair, generate_search_token};
use coordinode_storage::engine::partition::Partition;

fn open_db() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open db");
    (db, dir)
}

/// Seed SSE token postings through one committed MVCC transaction —
/// the `EncryptedIndex` store buffers its `Partition::Idx` writes on
/// the transaction.
fn commit_sse(
    engine: &coordinode_storage::engine::core::StorageEngine,
    body: impl FnOnce(&mut coordinode_storage::engine::transaction::Transaction),
) {
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_storage::engine::transaction::{CommitContext, Transaction};

    let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1));
    let read_ts = oracle.next();
    let mut txn = Transaction::begin(engine, Some(&oracle), read_ts);
    body(&mut txn);
    let wc = WriteConcern::majority();
    let ctx = CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    };
    txn.commit(&ctx).expect("commit sse tokens");
}

/// CREATE ENCRYPTED INDEX parses and executes without error.
#[test]
fn create_encrypted_index_ddl() {
    let (mut db, _dir) = open_db();

    db.execute_cypher("CREATE ENCRYPTED INDEX idx_ssn ON :Patient(ssn)")
        .expect("CREATE ENCRYPTED INDEX should succeed");

    // Verify index metadata persisted in schema partition.
    // Key format: encrypted_index:{name}
    let key = b"encrypted_index:idx_ssn";
    let val = db.engine().get(Partition::Schema, key).expect("get");
    assert!(
        val.is_some(),
        "encrypted index metadata should be persisted"
    );
}

/// DROP ENCRYPTED INDEX removes the metadata.
#[test]
fn drop_encrypted_index_ddl() {
    let (mut db, _dir) = open_db();

    db.execute_cypher("CREATE ENCRYPTED INDEX idx_email ON :User(email)")
        .expect("create");
    db.execute_cypher("DROP ENCRYPTED INDEX idx_email")
        .expect("drop");

    let key = b"encrypted_index:idx_email";
    let val = db.engine().get(Partition::Schema, key).expect("get");
    assert!(val.is_none(), "dropped index metadata should be gone");
}

/// E2E: insert encrypted data with token, then search via encrypted_match().
#[test]
fn encrypted_match_e2e_search() {
    let (mut db, _dir) = open_db();

    // Create encrypted index
    db.execute_cypher("CREATE ENCRYPTED INDEX idx_ssn ON :Patient(ssn)")
        .expect("create index");

    // Generate keys and tokens (client-side)
    let keys = KeyPair::generate();
    let token_alice = generate_search_token(b"123-45-6789", &keys.search_key);
    let token_bob = generate_search_token(b"987-65-4321", &keys.search_key);

    // Create patients
    db.execute_cypher("CREATE (p:Patient {name: 'Alice', ssn: 'encrypted_alice'})")
        .expect("create alice");
    db.execute_cypher("CREATE (p:Patient {name: 'Bob', ssn: 'encrypted_bob'})")
        .expect("create bob");

    // Get node IDs first (needs &mut db for execute_cypher)
    let alice_rows = db
        .execute_cypher("MATCH (p:Patient {name: 'Alice'}) RETURN p")
        .expect("find alice");
    let bob_rows = db
        .execute_cypher("MATCH (p:Patient {name: 'Bob'}) RETURN p")
        .expect("find bob");

    let alice_id = match alice_rows[0].get("p") {
        Some(coordinode_core::graph::types::Value::Int(id)) => *id as u64,
        other => panic!("expected Int for alice id, got {other:?}"),
    };
    let bob_id = match bob_rows[0].get("p") {
        Some(coordinode_core::graph::types::Value::Int(id)) => *id as u64,
        other => panic!("expected Int for bob id, got {other:?}"),
    };

    // Insert tokens into SSE index (server-side, via programmatic API)
    {
        let index = coordinode_search::encrypted::EncryptedIndex::new("Patient", "ssn");
        commit_sse(db.engine(), |txn| {
            index
                .insert(txn, &token_alice, alice_id)
                .expect("insert alice token");
            index
                .insert(txn, &token_bob, bob_id)
                .expect("insert bob token");
        });
    }

    // Search via encrypted_match() — pass token as hex-encoded string parameter
    let token_hex = hex_encode(token_alice.as_bytes());
    let results = db
        .execute_cypher(&format!(
            "MATCH (p:Patient) WHERE encrypted_match(p.ssn, '{token_hex}') RETURN p.name AS name"
        ))
        .expect("encrypted_match query");

    assert_eq!(results.len(), 1, "should find exactly Alice");
    assert_eq!(
        results[0].get("name"),
        Some(&coordinode_core::graph::types::Value::String(
            "Alice".into()
        ))
    );
}

/// encrypted_match with non-matching token returns empty.
#[test]
fn encrypted_match_no_results() {
    let (mut db, _dir) = open_db();

    db.execute_cypher("CREATE ENCRYPTED INDEX idx_email ON :User(email)")
        .expect("create index");
    db.execute_cypher("CREATE (u:User {name: 'Test', email: 'encrypted_data'})")
        .expect("create user");

    // Search with a random token that was never inserted
    let keys = KeyPair::generate();
    let random_token = generate_search_token(b"nonexistent@email.com", &keys.search_key);
    let token_hex = hex_encode(random_token.as_bytes());

    let results = db
        .execute_cypher(&format!(
            "MATCH (u:User) WHERE encrypted_match(u.email, '{token_hex}') RETURN u.name AS name"
        ))
        .expect("encrypted_match with no results");

    assert!(results.is_empty(), "no matching token → empty results");
}

/// encrypted_match combined with property filter in compound WHERE.
#[test]
fn encrypted_match_compound_where() {
    let (mut db, _dir) = open_db();

    db.execute_cypher("CREATE ENCRYPTED INDEX idx_ssn ON :Patient(ssn)")
        .expect("create index");

    let keys = KeyPair::generate();
    let token = generate_search_token(b"111-22-3333", &keys.search_key);

    // Create two patients with the same SSN token but different active status
    db.execute_cypher("CREATE (p:Patient {name: 'Active', ssn: 'enc1', active: true})")
        .expect("create active");
    db.execute_cypher("CREATE (p:Patient {name: 'Inactive', ssn: 'enc2', active: false})")
        .expect("create inactive");

    // Get IDs and insert same token for both
    let active_rows = db
        .execute_cypher("MATCH (p:Patient {name: 'Active'}) RETURN p")
        .expect("find active");
    let inactive_rows = db
        .execute_cypher("MATCH (p:Patient {name: 'Inactive'}) RETURN p")
        .expect("find inactive");

    let active_id = match active_rows[0].get("p") {
        Some(coordinode_core::graph::types::Value::Int(id)) => *id as u64,
        other => panic!("expected Int, got {other:?}"),
    };
    let inactive_id = match inactive_rows[0].get("p") {
        Some(coordinode_core::graph::types::Value::Int(id)) => *id as u64,
        other => panic!("expected Int, got {other:?}"),
    };

    {
        let index = coordinode_search::encrypted::EncryptedIndex::new("Patient", "ssn");
        commit_sse(db.engine(), |txn| {
            index.insert(txn, &token, active_id).expect("insert active");
            index
                .insert(txn, &token, inactive_id)
                .expect("insert inactive");
        });
    }

    // Compound WHERE: encrypted_match AND property filter
    let token_hex = hex_encode(token.as_bytes());
    let results = db
        .execute_cypher(&format!(
            "MATCH (p:Patient) \
             WHERE encrypted_match(p.ssn, '{token_hex}') AND p.active = true \
             RETURN p.name AS name"
        ))
        .expect("compound where");

    assert_eq!(results.len(), 1, "should find only the active patient");
    assert_eq!(
        results[0].get("name"),
        Some(&coordinode_core::graph::types::Value::String(
            "Active".into()
        ))
    );
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The names `query` returns, in order; a NULL is shown as `null`.
fn answers(db: &mut Database, query: &str) -> Vec<String> {
    let rows = db
        .execute_cypher(query)
        .unwrap_or_else(|e| panic!("{query}: {e}"));
    rows.iter()
        .map(|row| match row.get("out") {
            Some(Value::String(text)) => text.clone(),
            Some(Value::Bool(answer)) => answer.to_string(),
            Some(Value::Null) | None => "null".to_owned(),
            other => panic!("{query}: {other:?}"),
        })
        .collect()
}

/// Two labels with an encrypted index each on `ssn`, and a node without the
/// value: Ann and the clerk Cid hold the value searched for, Bob another one,
/// Dan none. The token is of Ann's value.
fn people() -> (Database, tempfile::TempDir, String) {
    let (mut db, dir) = open_db();
    for statement in [
        "CREATE ENCRYPTED INDEX patients ON :Patient(ssn)",
        "CREATE ENCRYPTED INDEX clerks ON :Clerk(ssn)",
        "CREATE (:Patient {name: 'Ann', ssn: 'c1', flag: false, rank: 1})",
        "CREATE (:Patient {name: 'Bob', ssn: 'c2', flag: true, rank: 2})",
        "CREATE (:Clerk {name: 'Cid', ssn: 'c3', flag: false, rank: 3})",
        "CREATE (:Patient {name: 'Dan', flag: false, rank: 4})",
        "MATCH (a:Patient {name: 'Ann'}), (b:Patient {name: 'Bob'}) CREATE (a)-[:KNOWS]->(b)",
    ] {
        db.execute_cypher(statement)
            .unwrap_or_else(|e| panic!("{statement}: {e}"));
    }
    let keys = KeyPair::generate();
    let sought = generate_search_token(b"123-45-6789", &keys.search_key);
    let other = generate_search_token(b"987-65-4321", &keys.search_key);
    for (label, name, token) in [
        ("Patient", "Ann", &sought),
        ("Patient", "Bob", &other),
        ("Clerk", "Cid", &sought),
    ] {
        let rows = db
            .execute_cypher(&format!("MATCH (p:{label} {{name: '{name}'}}) RETURN p"))
            .expect("find the node");
        let Some(Value::Int(id)) = rows[0].get("p") else {
            panic!("no node {name}");
        };
        let id = *id as u64;
        let index = EncryptedIndex::new(label, "ssn");
        commit_sse(db.engine(), |txn| {
            index.insert(txn, token, id).expect("insert the token");
        });
    }
    (db, dir, hex_encode(sought.as_bytes()))
}

/// The function answers for its own field and token wherever an expression
/// may stand, not only as a condition of its own in the WHERE of a MATCH.
#[test]
fn encrypted_match_answers_in_any_expression() {
    let (mut db, _dir, token) = people();
    let call = format!("encrypted_match(p.ssn, '{token}')");
    let patients = "MATCH (p:Patient)";
    for (query, expected) in [
        (
            format!("{patients} WHERE {call} OR p.flag = true RETURN p.name AS out ORDER BY out"),
            vec!["Ann", "Bob"],
        ),
        // Dan has no value, so neither the match nor its negation holds.
        (
            format!("{patients} WHERE NOT {call} RETURN p.name AS out ORDER BY out"),
            vec!["Bob"],
        ),
        (
            format!("{patients} RETURN {call} AS out ORDER BY p.rank"),
            vec!["true", "false", "null"],
        ),
        (
            format!(
                "{patients} RETURN CASE WHEN {call} THEN 'yes' ELSE 'no' END AS out ORDER BY p.rank"
            ),
            vec!["yes", "no", "no"],
        ),
        (
            format!("{patients} WITH p WHERE {call} RETURN p.name AS out"),
            vec!["Ann"],
        ),
        (
            format!("{patients} WHERE p.rank < 3 RETURN p.name AS out ORDER BY {call}"),
            vec!["Bob", "Ann"],
        ),
        (
            format!("{patients} WHERE {call} RETURN p.name AS out"),
            vec!["Ann"],
        ),
        // A NULL token is no token.
        (
            format!("{patients} RETURN encrypted_match(p.ssn, null) AS out LIMIT 1"),
            vec!["null"],
        ),
        (
            format!("{patients} WHERE encrypted_match(p.ssn, null) RETURN p.name AS out"),
            vec![],
        ),
        // The token of each row, not the first one's for all.
        (
            format!(
                "{patients} WITH p, CASE p.name WHEN 'Ann' THEN '{}' ELSE '{token}' END AS t \
                 RETURN encrypted_match(p.ssn, t) AS out ORDER BY p.rank",
                "00".repeat(32)
            ),
            vec!["false", "false", "null"],
        ),
        // A node a subquery takes from around it, and one a path holds.
        (
            format!(
                "{patients} WHERE EXISTS {{ MATCH (p)-[:KNOWS]->(q:Patient) WHERE {call} }} \
                 RETURN p.name AS out"
            ),
            vec!["Ann"],
        ),
        (
            format!(
                "MATCH path = (:Patient)-[:KNOWS]->(:Patient) \
                 RETURN any(p IN nodes(path) WHERE {call}) AS out"
            ),
            vec!["true"],
        ),
    ] {
        assert_eq!(answers(&mut db, &query), expected, "{query}");
    }
}

/// Each row is looked up in the index of its own label.
#[test]
fn encrypted_match_asks_the_index_of_each_rows_label() {
    let (mut db, _dir, token) = people();
    let call = format!("encrypted_match(p.ssn, '{token}')");
    for query in [
        format!("MATCH (p) WHERE {call} RETURN p.name AS out ORDER BY out"),
        format!("MATCH (p) WITH p WHERE {call} RETURN p.name AS out ORDER BY out"),
    ] {
        assert_eq!(answers(&mut db, &query), ["Ann", "Cid"], "{query}");
    }
}

/// A node that lost its value matches nothing, though its token is still in
/// the index.
#[test]
fn encrypted_match_is_null_once_the_value_is_gone() {
    let (mut db, _dir, token) = people();
    db.execute_cypher("MATCH (p:Patient {name: 'Ann'}) REMOVE p.ssn")
        .expect("remove the value");
    let call = format!("encrypted_match(p.ssn, '{token}')");
    let filtered = format!("MATCH (p:Patient) WHERE {call} RETURN p.name AS out");
    assert!(answers(&mut db, &filtered).is_empty());
    let column = format!("MATCH (p:Patient {{name: 'Ann'}}) RETURN {call} AS out");
    assert_eq!(answers(&mut db, &column), ["null"]);
}

/// What cannot be looked up is refused, as a condition and as a column alike:
/// no row comes back unchecked.
#[test]
fn encrypted_match_refuses_what_no_index_answers() {
    let (mut db, _dir, token) = people();
    db.execute_cypher("CREATE (:Guest {name: 'Eve', ssn: 'c5'})")
        .expect("create a guest");
    let short = &token[..32];
    for (pattern, call, told) in [
        (
            "(p:Patient)",
            format!("encrypted_match(p.name, '{token}')"),
            ":Patient(name)",
        ),
        (
            "(p:Guest)",
            format!("encrypted_match(p.ssn, '{token}')"),
            ":Guest(ssn)",
        ),
        (
            "(p:Patient)",
            format!("encrypted_match('c1', '{token}')"),
            "property of a node",
        ),
        (
            "(p:Patient)",
            format!("encrypted_match(p.ssn, '{short}')"),
            "32 bytes",
        ),
        (
            "(p:Patient)",
            "encrypted_match(p.ssn, 7)".to_owned(),
            "32 bytes",
        ),
        (
            "(p:Patient)",
            "encrypted_match(p.ssn)".to_owned(),
            "property of a node",
        ),
    ] {
        for query in [
            format!("MATCH {pattern} WHERE {call} RETURN p.name AS out"),
            format!("MATCH {pattern} RETURN {call} AS out"),
        ] {
            let refused = db
                .execute_cypher(&query)
                .err()
                .unwrap_or_else(|| panic!("answered: {query}"))
                .to_string();
            assert!(refused.contains(told), "{query}: {refused}");
        }
    }
    db.execute_cypher("DROP ENCRYPTED INDEX patients")
        .expect("drop the index");
    let query =
        format!("MATCH (p:Patient) WHERE encrypted_match(p.ssn, '{token}') RETURN p.name AS out");
    assert!(db.execute_cypher(&query).is_err(), "the index is dropped");
}
