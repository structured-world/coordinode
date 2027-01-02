//! `recordVersion(n)` over an embedded store: the revision comes with the read
//! of the node's value, whatever finds the node, and costs no other read.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;

use coordinode_core::graph::types::Value;
use coordinode_embed::{Database, DatabaseError};
use coordinode_query::executor::row::Row;
use coordinode_storage::engine::node_reads::NodeReads;

/// The committed revision of each node, by its id.
type Revisions = BTreeMap<i64, u64>;

fn open_db() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open db");
    (db, dir)
}

fn run(db: &mut Database, query: &str) -> Vec<Row> {
    db.execute_cypher(query)
        .unwrap_or_else(|e| panic!("{query}: {e}"))
}

fn int(row: &Row, column: &str) -> i64 {
    match row.get(column) {
        Some(Value::Int(value)) => *value,
        other => panic!("expected an integer {column}, got {other:?}"),
    }
}

/// The revision in `column`: eight big-endian bytes.
fn revision(row: &Row, column: &str) -> u64 {
    match row.get(column) {
        Some(Value::Binary(bytes)) => {
            u64::from_be_bytes(bytes.as_slice().try_into().expect("eight bytes"))
        }
        other => panic!("expected a revision in {column}, got {other:?}"),
    }
}

/// Run `statement`, which returns the `id` of the one node it writes, in a
/// transaction of its own, and note the commit as that node's revision.
fn write(db: &mut Database, statement: &str, revisions: &mut Revisions) -> i64 {
    let tx = db.begin_transaction().expect("begin");
    let rows = db
        .execute_in_transaction(tx, statement, None)
        .unwrap_or_else(|e| panic!("{statement}: {e}"));
    let commit = db.commit_transaction(tx).expect("commit").commit_ts;
    let id = int(&rows[0], "id");
    revisions.insert(id, commit.as_raw());
    id
}

/// What `query` answers, and the reads of node records it took.
fn counted(db: &mut Database, query: &str) -> (Vec<Row>, NodeReads) {
    let before = db.engine().node_reads();
    let rows = run(db, query);
    (rows, db.engine().node_reads().since(before))
}

/// The id and state of each row, in id order.
fn states(rows: &[Row]) -> Vec<(i64, Value)> {
    let mut states: Vec<(i64, Value)> = rows
        .iter()
        .map(|row| (int(row, "id"), row["state"].clone()))
        .collect();
    states.sort_unstable_by_key(|(id, _)| *id);
    states
}

/// How a query comes to the records of the nodes it returns.
#[derive(Clone, Copy)]
enum ReadBy {
    /// Any way that reads those records and no other.
    Alone,
    /// All of them at once, by the keys an index gave.
    Batch,
    /// Along with the records of nodes it goes through.
    Others,
}

/// A query asking for revisions goes to the store exactly as often, and for as
/// many keys, as the same query without them, whichever way it finds its nodes.
/// The two forms run in turn on plans made before, over nodes changed in
/// between: neither takes anything from the other, and each run answers with
/// the revisions of the values it returns.
#[test]
fn a_revision_costs_no_read_and_plans_alternate() {
    const NODES: usize = 8;
    let (mut db, _dir) = open_db();
    let mut revisions = Revisions::new();
    run(&mut db, "CREATE UNIQUE INDEX item_rank ON :Item(rank)");
    run(&mut db, "CREATE INDEX item_kind ON :Item(kind)");
    let ids: Vec<i64> = (0..NODES)
        .map(|rank| {
            let item = format!(
                "CREATE (n:Item {{rank: {rank}, kind: 'x', state: 'new'}}) RETURN id(n) AS id"
            );
            write(&mut db, &item, &mut revisions)
        })
        .collect();
    run(
        &mut db,
        "MATCH (a:Item {rank: 0}) MATCH (n:Item) WHERE n.rank > 0 CREATE (a)-[:NEXT]->(n)",
    );

    let by_id = format!("MATCH (n:Item) WHERE id(n) = {}", ids[1]);
    let shapes = [
        // How the nodes are found, how many, and by which reads.
        (by_id.as_str(), 1, ReadBy::Alone),
        ("MATCH (n:Item {rank: 1})", 1, ReadBy::Alone),
        ("MATCH (n:Item {kind: 'x'})", NODES, ReadBy::Batch),
        ("MATCH (n:Item)", NODES, ReadBy::Alone),
        ("MATCH (n)", NODES, ReadBy::Alone),
        (
            "MATCH (:Item {rank: 0})-[:NEXT]->(n:Item)",
            NODES - 1,
            ReadBy::Others,
        ),
    ];
    for (found_by, nodes, read_by) in shapes {
        let plain = format!("{found_by} RETURN id(n) AS id, n.state AS state");
        let asking = format!("{plain}, recordVersion(n) AS version, recordVersion(n) AS again");
        // Both plans are made, and what a first run looks up once is known.
        run(&mut db, &plain);
        run(&mut db, &asking);

        for round in 0..3 {
            let changed = format!(
                "MATCH (n:Item) WHERE id(n) = {} SET n.state = '{round}' RETURN id(n) AS id",
                ids[1]
            );
            write(&mut db, &changed, &mut revisions);

            let (rows, reads) = counted(&mut db, &plain);
            let (versioned, asking_reads) = counted(&mut db, &asking);
            assert_eq!(asking_reads, reads, "{asking}");
            let records = reads.gets + reads.batched_keys + reads.scanned;
            let expected = match read_by {
                ReadBy::Alone => records == nodes as u64,
                ReadBy::Batch => {
                    let batched = NodeReads {
                        batches: 1,
                        batched_keys: nodes as u64,
                        ..NodeReads::default()
                    };
                    reads == batched
                }
                ReadBy::Others => records >= nodes as u64,
            };
            assert!(expected, "{plain}: {reads:?}");

            assert_eq!(rows.len(), nodes, "{plain}");
            assert!(rows.iter().all(|row| row.len() == 2), "{plain}: {rows:?}");
            assert_eq!(states(&versioned), states(&rows), "{asking}");
            for row in &versioned {
                assert_eq!(row.len(), 4, "{asking}: {row:?}");
                let own = revisions[&int(row, "id")];
                assert_eq!(revision(row, "version"), own, "{asking}");
                assert_eq!(revision(row, "again"), own, "{asking}");
            }
        }
    }
}

/// A subquery asking for the revision of a node of its own costs the walk
/// around it nothing, though that walk ends at nodes of the same name: it only
/// counts them, so it reads no record of theirs whether or not the call is
/// there.
#[test]
fn a_subquery_asking_for_its_own_node_leaves_the_outer_walk_alone() {
    let (mut db, _dir) = open_db();
    run(
        &mut db,
        "CREATE (:Item {rank: 0})-[:NEXT]->(:Item {rank: 1})-[:NEXT]->(:Item {rank: 2})",
    );
    run(&mut db, "CREATE (:Other {rank: 9})");
    let walk = |condition: &str| {
        format!(
            "MATCH (a:Item)-[:NEXT*1..3]->(n) WITH count(DISTINCT n) AS k \
             RETURN k, EXISTS {{ MATCH (n:Other) WHERE {condition} }} AS found"
        )
    };
    let plain = walk("n.rank IS NOT NULL");
    let asking = walk("recordVersion(n) IS NOT NULL");
    // Both plans are made, and what a first run looks up once is known.
    run(&mut db, &plain);
    run(&mut db, &asking);

    let (rows, reads) = counted(&mut db, &plain);
    let (versioned, asking_reads) = counted(&mut db, &asking);
    for rows in [&rows, &versioned] {
        assert_eq!(rows.len(), 1);
        assert_eq!(int(&rows[0], "k"), 2);
        assert_eq!(rows[0].get("found"), Some(&Value::Bool(true)));
    }
    assert_eq!(asking_reads, reads);
}

/// Every way a statement binds a node brings the revision of the value read,
/// through what comes between the read and the call.
#[test]
fn every_way_of_binding_a_node_brings_its_revision() {
    let (mut db, _dir) = open_db();
    let mut revisions = Revisions::new();
    run(
        &mut db,
        "CREATE VECTOR INDEX item_emb ON :Item(emb) OPTIONS {metric: \"l2\"}",
    );
    run(&mut db, "CREATE TEXT INDEX item_body ON :Item(body)");
    let first = write(
        &mut db,
        "CREATE (n:Item {rank: 0, emb: [1.0, 0.0], body: 'red bird'}) RETURN id(n) AS id",
        &mut revisions,
    );
    let second = write(
        &mut db,
        "CREATE (n:Item {rank: 1, emb: [0.0, 1.0], body: 'blue fish'}) RETURN id(n) AS id",
        &mut revisions,
    );
    run(
        &mut db,
        "MATCH (a:Item {rank: 0}) MATCH (b:Item {rank: 1}) CREATE (a)-[:NEXT]->(b)",
    );

    for (query, node) in [
        (
            "MATCH (n:Item) WHERE text_match(n.body, 'fish') RETURN recordVersion(n) AS version",
            second,
        ),
        (
            "MATCH (n:Item) WITH n, vector_distance(n.emb, [0.0, 1.0]) AS d ORDER BY d LIMIT 1 \
             RETURN recordVersion(n) AS version",
            second,
        ),
        (
            "MATCH (n:Item {rank: 0}) RETURN DISTINCT recordVersion(n) AS version",
            first,
        ),
        (
            "MATCH (n:Item) WITH n ORDER BY n.rank DESC LIMIT 1 RETURN recordVersion(n) AS version",
            second,
        ),
        (
            "MATCH (:Item {rank: 0})-[:NEXT*1..3]->(n:Item) RETURN recordVersion(n) AS version",
            second,
        ),
        (
            "MATCH (:Item {rank: 0}) OPTIONAL MATCH (n:Item {rank: 1}) \
             RETURN recordVersion(n) AS version",
            second,
        ),
        // A node the statement finds and does not change keeps its own.
        (
            "MERGE (n:Item {rank: 0}) RETURN recordVersion(n) AS version",
            first,
        ),
        // The call stands where a row is lent to a condition.
        (
            "MATCH (n:Item) WHERE n.rank = 1 AND EXISTS { MATCH (m)-[:NEXT]->(n) \
             WHERE recordVersion(m) IS NOT NULL AND recordVersion(n) IS NOT NULL } \
             RETURN recordVersion(n) AS version",
            second,
        ),
        // A subquery reads the nodes of its pattern itself, the outer one it
        // starts from as well.
        (
            "MATCH (n:Item {rank: 0}) WITH [(n)-[:NEXT]->(m) | recordVersion(n)] AS v \
             RETURN v[0] AS version",
            first,
        ),
        (
            "MATCH (n:Item {rank: 0}) WITH [(n)-[:NEXT]->(m) | recordVersion(m)] AS v \
             RETURN v[0] AS version",
            second,
        ),
        (
            "MATCH (n:Item {rank: 0}) \
             WITH COLLECT { MATCH (n)-[:NEXT]->(m) RETURN recordVersion(n) } AS v \
             RETURN v[0] AS version",
            first,
        ),
        (
            "MATCH (n:Item {rank: 0}) CALL { WITH n WITH n AS m RETURN recordVersion(m) AS v } \
             RETURN v AS version",
            first,
        ),
        // A column of the statement's own, whatever it is called, takes
        // nothing from the revision nor gives it anything.
        (
            "MATCH (n:Item {rank: 1}) WITH n, n AS `version:n`, n.rank AS version \
             RETURN recordVersion(n) AS version",
            second,
        ),
        // The name a call would give stays the outer node's where the call
        // finds nothing, and goes to the node it finds otherwise.
        (
            "MATCH (n:Item {rank: 0}) OPTIONAL CALL { MATCH (n:Absent) RETURN n } \
             RETURN recordVersion(n) AS version",
            first,
        ),
        (
            "MATCH (n:Item {rank: 0}) CALL { MATCH (n:Item {rank: 1}) RETURN n } \
             RETURN recordVersion(n) AS version",
            second,
        ),
    ] {
        let rows = run(&mut db, query);
        assert_eq!(rows.len(), 1, "{query}: {rows:?}");
        assert_eq!(revision(&rows[0], "version"), revisions[&node], "{query}");
    }
}

/// Whichever way a transaction finds a node it has changed itself, the node
/// has no revision before the commit: neither where the whole record was
/// written nor where a change below one property waits beside the stored
/// record. A node it left alone keeps its own.
#[test]
fn a_node_changed_by_its_own_transaction_has_no_revision() {
    let (mut db, _dir) = open_db();
    let mut revisions = Revisions::new();
    run(&mut db, "CREATE UNIQUE INDEX item_rank ON :Item(rank)");
    run(&mut db, "CREATE INDEX item_kind ON :Item(kind)");
    run(
        &mut db,
        "CREATE NODE TYPE Changed IMPLIES (Item) \
         WITH (rank: INT, kind: STRING, state: STRING, doc: DOCUMENT)",
    );
    let changed = write(
        &mut db,
        "CREATE (n:Changed {rank: 0, kind: 'x', doc: {at: 0}}) RETURN id(n) AS id",
        &mut revisions,
    );
    let left = write(
        &mut db,
        "CREATE (n:Item {rank: 1, kind: 'y'}) RETURN id(n) AS id",
        &mut revisions,
    );
    run(
        &mut db,
        "MATCH (a:Item {rank: 1}) MATCH (b:Item {rank: 0}) CREATE (a)-[:NEXT]->(b)",
    );

    let by_id = format!("MATCH (n:Item) WHERE id(n) = {changed}");
    for change in ["SET n.state = 'new'", "SET n.doc.at = 1"] {
        for found_by in [
            by_id.as_str(),
            "MATCH (n:Item {rank: 0})",
            "MATCH (n:Item {kind: 'x'})",
            "MATCH (n:Changed)",
            "MATCH (n) WHERE n.rank = 0",
            "MATCH (:Item {rank: 1})-[:NEXT]->(n:Item)",
            "MATCH (:Item {rank: 1})-[:NEXT*1..3]->(n:Item)",
        ] {
            let tx = db.begin_transaction().expect("begin");
            let statement = format!("MATCH (n:Item {{rank: 0}}) {change}");
            db.execute_in_transaction(tx, &statement, None)
                .unwrap_or_else(|e| panic!("{statement}: {e}"));
            let other = "MATCH (n:Item {rank: 1}) RETURN recordVersion(n) AS version";
            let rows = db
                .execute_in_transaction(tx, other, None)
                .unwrap_or_else(|e| panic!("{other}: {e}"));
            assert_eq!(revision(&rows[0], "version"), revisions[&left], "{change}");

            let asking = format!("{found_by} RETURN recordVersion(n) AS version");
            let refused = db.execute_in_transaction(tx, &asking, None);
            assert!(
                matches!(refused, Err(DatabaseError::RevisionUnavailable { .. })),
                "{change}, {asking}: {refused:?}"
            );
            // The refusal ended the transaction and its change with it.

            let rows = run(&mut db, &asking);
            assert_eq!(rows.len(), 1, "{asking}: {rows:?}");
            assert_eq!(revision(&rows[0], "version"), revisions[&changed]);
        }
    }
}

/// Each run of a loop's body sees the row the loop was given: the properties
/// of a node a run before it changed and the node's revision are both of the
/// state the query read, never one of that and the other of a later one.
/// After the loop the node has no revision before the commit.
#[test]
fn a_loop_pairs_a_revision_with_the_properties_read_with_it() {
    const LOOK: &str = "MATCH (n:Item) \
                        RETURN n.at AS at, n.was AS was, n.seen AS seen, \
                        recordVersion(n) AS version";
    let (mut db, _dir) = open_db();
    run(&mut db, "CREATE (:Item {at: 0})");
    for changing in [
        "MATCH (n:Item) \
         FOREACH (i IN [7, 9] | SET n.seen = recordVersion(n), n.was = n.at, n.at = i)",
        "MATCH (n:Item) FOREACH (i IN [7, 9] | \
         FOREACH (j IN [i] | SET n.seen = recordVersion(n), n.was = n.at, n.at = j))",
        "MATCH (n:Item) UNWIND [7, 9] AS i \
         FOREACH (v IN [recordVersion(n)] | SET n.seen = v, n.was = n.at, n.at = i)",
    ] {
        run(&mut db, "MATCH (n:Item) SET n.at = 1");
        let read = run(&mut db, LOOK);
        assert_eq!(int(&read[0], "at"), 1, "{changing}");

        let asking = format!("{changing} WITH n RETURN recordVersion(n) AS version");
        let refused = db.execute_cypher(&asking);
        assert!(
            matches!(refused, Err(DatabaseError::RevisionUnavailable { .. })),
            "{asking}: {refused:?}"
        );
        assert_eq!(run(&mut db, LOOK), read, "a refused statement left a write");

        run(&mut db, changing);
        let left = run(&mut db, LOOK);
        let seen = revision(&left[0], "seen");
        assert_eq!(seen, revision(&read[0], "version"), "{changing}");
        let numbers = (int(&left[0], "was"), int(&left[0], "at"));
        assert_eq!(numbers, (1, 9), "{changing}");
    }
}

/// A node whose value no single committed record holds has no revision to
/// give: a temporal node, put together from its history, and a row of a
/// columnar table. The call is refused typed; the same read without it answers.
#[test]
fn a_node_without_one_record_has_no_revision() {
    let (mut db, _dir) = open_db();
    for (declared, created, read) in [
        (
            "CREATE NODE TYPE Emp TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
            "CREATE (:Emp {name: 'a', valid_from: 100})",
            "MATCH (n:Emp) RETURN n.name AS name",
        ),
        (
            "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
            "CREATE (:Trade {id: 1, qty: 10})",
            "MATCH (n:Trade) RETURN n.qty AS qty",
        ),
    ] {
        run(&mut db, declared);
        run(&mut db, created);
        assert_eq!(run(&mut db, read).len(), 1, "{read}");
        let asking = format!("{read}, recordVersion(n) AS version");
        let refused = db.execute_cypher(&asking);
        assert!(
            matches!(refused, Err(DatabaseError::RevisionUnavailable { .. })),
            "{asking}: {refused:?}"
        );
    }
}
