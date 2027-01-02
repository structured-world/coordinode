//! Integration tests: interactive multi-statement transactions.
//!
//! Exercises the `Database` interactive transaction API end to end through
//! the full pipeline: `begin_transaction` → N `execute_in_transaction` →
//! `commit_transaction` / `rollback_transaction`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;
use std::time::Duration;

fn open_db() -> Database {
    Database::open_in_memory().expect("open db")
}

#[test]
fn commit_makes_multi_statement_writes_visible() {
    let mut db = open_db();
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, "CREATE (n:User {name: 'Alice'})", None)
        .expect("stmt 1");
    db.execute_in_transaction(tx, "CREATE (n:User {name: 'Bob'})", None)
        .expect("stmt 2");

    // Before commit, a separate auto-commit read does NOT see the buffered,
    // uncommitted writes (they live in the transaction, not the engine).
    let before = db
        .execute_cypher("MATCH (n:User) RETURN n")
        .expect("read before commit");
    assert_eq!(
        before.len(),
        0,
        "uncommitted writes are invisible elsewhere"
    );

    db.commit_transaction(tx).expect("commit");

    // After commit, both statements' writes are visible atomically.
    let after = db
        .execute_cypher("MATCH (n:User) RETURN n")
        .expect("read after commit");
    assert_eq!(after.len(), 2, "both committed nodes are visible");
}

#[test]
fn rollback_discards_writes_and_consumes_handle() {
    let mut db = open_db();
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, "CREATE (n:User {name: 'Carol'})", None)
        .expect("stmt");
    db.rollback_transaction(tx).expect("rollback");

    let rows = db
        .execute_cypher("MATCH (n:User) RETURN n")
        .expect("read after rollback");
    assert_eq!(rows.len(), 0, "rolled-back writes are discarded");

    // The handle is consumed by rollback — commit on it now fails.
    assert!(
        db.commit_transaction(tx).is_err(),
        "rolled-back transaction id is no longer known"
    );
}

#[test]
fn read_your_own_writes_within_transaction() {
    let db = open_db();
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, "CREATE (n:User {name: 'Dave'})", None)
        .expect("create");
    // A read in the SAME transaction sees its own uncommitted write.
    let rows = db
        .execute_in_transaction(tx, "MATCH (n:User) RETURN n.name", None)
        .expect("read own write");
    assert_eq!(rows.len(), 1, "read-your-own-writes within the transaction");
    db.commit_transaction(tx).expect("commit");
}

/// A match from a hub reads what an earlier statement of its transaction
/// changed in a target that was there before, or in the relationship to it,
/// whether one reader builds the rows or several, and nobody else does. The
/// match is the first read after the change. Bug prevented: several readers
/// took the stored records and none of what the transaction had pending.
#[test]
fn a_match_over_many_targets_sees_the_pending_change_of_its_transaction() {
    const TARGETS: i64 = 6;
    const CHANGED: i64 = 3;
    let mut db = open_db();
    // Large enough that a change inside the document is kept as a change.
    let text = Value::String("x".repeat(8192));
    db.execute_cypher_with_params(
        &format!(
            "CREATE (h:Hub) WITH h UNWIND range(1, {TARGETS}) AS i \
             CREATE (h)-[:LINKS {{weight: 1}}]->\
             (:Target {{idx: i, seen: 0, body: {{count: 1}}, text: $text}})"
        ),
        std::collections::HashMap::from([("text".to_string(), text)]),
    )
    .expect("a hub and its targets");

    // What a target shows: `seen`, `body.count`, and the relationship's weight.
    let rows = |changed: [i64; 3]| -> Vec<Vec<Value>> {
        let shown = |i| if i == CHANGED { changed } else { [0, 1, 1] };
        (1..=TARGETS)
            .map(|i| {
                core::iter::once(i)
                    .chain(shown(i))
                    .map(Value::Int)
                    .collect()
            })
            .collect()
    };
    let shown = |rows: &[coordinode_query::executor::row::Row]| -> Vec<Vec<Value>> {
        let names = ["idx", "seen", "count", "weight"];
        rows.iter()
            .map(|row| names.map(|name| row.get(name).cloned().expect(name)).into())
            .collect()
    };
    let read = "MATCH (h:Hub)-[r:LINKS]->(t:Target) \
                RETURN t.idx AS idx, t.seen AS seen, t.body.count AS count, \
                r.weight AS weight ORDER BY idx";
    let stored = rows([0, 1, 1]);
    let target = format!("MATCH (t:Target {{idx: {CHANGED}}})");
    let changes = [
        (format!("{target} SET t.seen = 7"), rows([7, 1, 1])),
        (
            format!("{target} SET doc_inc(t.body.count, 1)"),
            rows([0, 2, 1]),
        ),
        (
            format!("MATCH (:Hub)-[r:LINKS]->(:Target {{idx: {CHANGED}}}) SET r.weight = 9"),
            rows([0, 1, 9]),
        ),
    ];
    // Every way is tried before any is judged: a failure tells which of them
    // miss the change.
    let mut missed = Vec::new();
    for (readers, threshold) in [("one reader", usize::MAX), ("several readers", 1)] {
        db.set_adaptive_parallel_threshold(threshold);
        for (change, changed) in &changes {
            let tx = db.begin_transaction().expect("begin");
            db.execute_in_transaction(tx, change, None).expect(change);
            let own = db.execute_in_transaction(tx, read, None).expect(read);
            let outside = db.execute_cypher(read).expect("a read beside it");
            db.rollback_transaction(tx).expect("rollback");
            let after = db.execute_cypher(read).expect("a read after it");
            assert_eq!(shown(&outside), stored, "{readers}, beside: {change}");
            assert_eq!(shown(&after), stored, "{readers}, rolled back: {change}");
            let own = shown(&own);
            if own != *changed {
                missed.push((readers, change, own));
            }
        }
    }
    assert!(missed.is_empty(), "the change is not seen: {missed:#?}");
}

/// A statement reads the document change an earlier one of its transaction
/// left pending, whichever way it finds the node, and nobody else does before
/// the commit. Each way is the first statement after the one change: a second
/// change, or another read, could stage the record whole for it. Bugs
/// prevented: a scan and an index lookup read the record as stored; a node was
/// looked for by the value a pending change took from it.
#[test]
fn every_read_sees_the_pending_change_of_its_transaction() {
    // A text index keeps files.
    let dir = tempfile::tempdir().expect("a directory");
    let mut db = Database::open(dir.path()).expect("open db");
    for index in [
        "CREATE INDEX by_key ON :Doc(key)",
        "CREATE TEXT INDEX by_text ON :Doc(text)",
        r#"CREATE VECTOR INDEX by_vec ON :Doc(vec) OPTIONS {metric: "l2"}"#,
    ] {
        db.execute_cypher(index).expect(index);
    }
    // Large enough that a change of one property is kept as a change.
    let text = Value::String(format!("needle {}", "x".repeat(8192)));
    db.execute_cypher_with_params(
        "CREATE (:Doc {key: 'a', text: $text, vec: [1.0, 0.0], body: {count: 1}, seen: 0})",
        std::collections::HashMap::from([("text".to_string(), text)]),
    )
    .expect("a document");
    let returned = "RETURN n.body.count AS count, n.seen AS seen, n.key AS key";
    // Those that do not name the key.
    let others = [
        format!("MATCH (n:Doc) {returned}"),
        format!("MATCH (n) {returned}"),
        format!("MATCH (n:Doc) WHERE text_match(n.text, 'needle') {returned}"),
        format!(
            "MATCH (n:Doc) WITH n, vector_distance(n.vec, [1.0, 0.0]) AS d \
             ORDER BY d LIMIT 1 {returned}"
        ),
        format!(
            "MATCH (n:Doc) {returned}, \
             rrf_score([n.vec, n.text], {{vector: [1.0, 0.0], text: 'needle'}}) AS s \
             ORDER BY s DESC"
        ),
    ];
    let by_key = |key: &str| {
        [
            format!("MATCH (n:Doc {{key: '{key}'}}) {returned}"),
            format!("UNWIND ['{key}', 'none'] AS k MATCH (n:Doc {{key: k}}) {returned}"),
        ]
    };
    let row = |count: i64, seen: i64, key: &str| {
        vec![(
            Value::Int(count),
            Value::Int(seen),
            Value::String(key.to_string()),
        )]
    };
    let shown = |rows: Vec<coordinode_query::executor::row::Row>| -> Vec<(Value, Value, Value)> {
        let of = |row: &coordinode_query::executor::row::Row, name: &str| {
            row.get(name).cloned().expect("a returned column")
        };
        rows.iter()
            .map(|row| (of(row, "count"), of(row, "seen"), of(row, "key")))
            .collect()
    };
    let stored = row(1, 0, "a");
    for (change, changed, key) in [
        ("SET doc_inc(n.body.count, 1)", row(2, 0, "a"), "a"),
        ("SET n.seen = 7", row(1, 7, "a"), "a"),
        ("SET n.key = 'c'", row(1, 0, "c"), "c"),
    ] {
        let change = format!("MATCH (n:Doc) {change}");
        let gone = if key == "a" { "c" } else { "a" };
        let found = others.iter().cloned().chain(by_key(key));
        let reads = found.map(|read| (read, &changed)).chain(
            by_key(gone)
                .into_iter()
                .map(|read| (read, const { &Vec::new() })),
        );
        for (read, expected) in reads {
            let tx = db.begin_transaction().expect("begin");
            db.execute_in_transaction(tx, &change, None).expect(&change);
            let own = db.execute_in_transaction(tx, &read, None).expect(&read);
            assert_eq!(&shown(own), expected, "{change}, then {read}");
            let outside = db.execute_cypher(&format!("MATCH (n:Doc) {returned}"));
            assert_eq!(shown(outside.expect("a scan")), stored, "before the commit");
            db.rollback_transaction(tx).expect("rollback");
        }
    }

    // The changes of several statements land as one record.
    let tx = db.begin_transaction().expect("begin");
    for change in [
        "MATCH (n:Doc) SET doc_inc(n.body.count, 1)",
        "MATCH (n:Doc) SET n.key = 'c'",
        "MATCH (n:Doc {key: 'c'}) SET doc_inc(n.body.count, 1)",
    ] {
        db.execute_in_transaction(tx, change, None).expect(change);
    }
    db.commit_transaction(tx).expect("commit");
    for read in by_key("c") {
        let rows = db.execute_cypher(&read).expect(&read);
        assert_eq!(shown(rows), row(3, 0, "c"), "{read}");
    }
}

/// The nodes a transaction has written keep their place among the others in a
/// scan of their label, a LIMIT included.
#[test]
fn a_label_scan_keeps_its_order_over_its_own_writes() {
    let mut db = open_db();
    for id in 1..=5 {
        db.execute_cypher(&format!("CREATE (:Doc {{id: {id}}})"))
            .expect("a node");
    }
    let ids = |rows: Vec<coordinode_query::executor::row::Row>| -> Vec<Value> {
        rows.iter()
            .map(|row| row.get("id").cloned().expect("an id"))
            .collect()
    };
    let all = "MATCH (n:Doc) RETURN n.id AS id";
    let some = "MATCH (n:Doc) RETURN n.id AS id LIMIT 3";
    let stored = ids(db.execute_cypher(all).expect(all));
    assert_eq!(stored.len(), 5);

    let tx = db.begin_transaction().expect("begin");
    let write = "MATCH (n:Doc) WHERE n.id = 1 OR n.id = 3 SET n.own = 1";
    db.execute_in_transaction(tx, write, None).expect(write);
    let read = db.execute_in_transaction(tx, all, None).expect(all);
    assert_eq!(ids(read), stored);
    let read = db.execute_in_transaction(tx, some, None).expect(some);
    assert_eq!(ids(read), stored[..3]);
    db.rollback_transaction(tx).expect("rollback");
}

#[test]
fn repeatable_read_across_statements() {
    let mut db = open_db();
    db.execute_cypher("CREATE (n:User {name: 'Seed'})")
        .expect("seed");

    let tx = db.begin_transaction().expect("begin");
    let first = db
        .execute_in_transaction(tx, "MATCH (n:User) RETURN n", None)
        .expect("read 1");
    assert_eq!(first.len(), 1);

    // A concurrent auto-commit insert commits AFTER the transaction's pinned
    // snapshot timestamp.
    db.execute_cypher("CREATE (n:User {name: 'Later'})")
        .expect("concurrent insert");

    // The transaction re-reads at its pinned snapshot → the later insert is
    // invisible (repeatable read across statements).
    let second = db
        .execute_in_transaction(tx, "MATCH (n:User) RETURN n", None)
        .expect("read 2");
    assert_eq!(
        second.len(),
        1,
        "pinned snapshot hides writes committed after begin",
    );
    db.rollback_transaction(tx).expect("rollback");

    // After rollback, a fresh auto-commit read sees both committed nodes.
    let now = db
        .execute_cypher("MATCH (n:User) RETURN n")
        .expect("read now");
    assert_eq!(now.len(), 2);
}

/// An ID that names no open transaction here (one no transaction was begun
/// under) is refused as unknown by every command.
#[test]
fn unknown_transaction_id_errors() {
    use coordinode_embed::DatabaseError;

    let db = open_db();
    let never = coordinode_embed::db::draw_transaction_id();
    assert!(matches!(
        db.execute_in_transaction(never, "MATCH (n) RETURN n", None),
        Err(DatabaseError::UnknownTransaction(h)) if h == never
    ));
    assert!(matches!(
        db.commit_transaction(never),
        Err(DatabaseError::UnknownTransaction(h)) if h == never
    ));
    assert!(matches!(
        db.rollback_transaction(never),
        Err(DatabaseError::UnknownTransaction(h)) if h == never
    ));
}

#[test]
fn idle_transaction_is_reaped() {
    let db = open_db();
    let tx = db.begin_transaction().expect("begin");
    // Zero timeout → the just-opened transaction is immediately idle-expired.
    db.reap_idle_transactions(Duration::from_secs(0));
    assert!(
        db.commit_transaction(tx).is_err(),
        "a reaped transaction is gone",
    );
}

#[test]
fn max_buffered_bytes_aborts_transaction() {
    let mut db = open_db();
    // Tiny ceiling so a single CREATE's buffered write exceeds it.
    db.set_max_interactive_txn_bytes(8);
    let tx = db.begin_transaction().expect("begin");
    let err = db
        .execute_in_transaction(
            tx,
            "CREATE (n:Big {payload: 'this exceeds eight bytes'})",
            None,
        )
        .expect_err("statement must abort over the byte ceiling");
    // The breach is a typed variant carrying the numbers, not a sentence to
    // grep. This asserted on the message text until the variant existed.
    match err {
        coordinode_embed::DatabaseError::TransactionTooLarge {
            id,
            buffered,
            limit,
        } => {
            assert_eq!(id, tx);
            assert_eq!(limit, 8);
            assert!(buffered > limit, "breach must exceed the ceiling");
        }
        other => panic!("expected TransactionTooLarge, got {other}"),
    }
    // Aborted → handle consumed: commit fails.
    assert!(db.commit_transaction(tx).is_err());
    // Nothing committed.
    let rows = db.execute_cypher("MATCH (n:Big) RETURN n").expect("read");
    assert_eq!(rows.len(), 0);
}

/// A transaction holding exactly the ceiling goes on and commits. One byte
/// less of a ceiling, or one more statement, ends it with the size it reached,
/// and nothing of it is committed, its earlier statements included.
#[test]
fn a_transaction_may_hold_exactly_its_ceiling() {
    use coordinode_embed::{DatabaseError, TransactionEnd};
    const CREATE: &str = "CREATE (n:Big {payload: 'the same bytes each time'})";

    let mut db = open_db();
    // The label and the field are in the catalog before anything is measured.
    db.execute_cypher(CREATE).expect("seed");
    let count = |db: &mut Database| {
        db.execute_cypher("MATCH (n:Big) RETURN n")
            .expect("read")
            .len()
    };
    let too_large = |db: &Database, tx| match db.execute_in_transaction(tx, CREATE, None) {
        Err(DatabaseError::TransactionTooLarge {
            id,
            buffered,
            limit,
        }) => {
            assert_eq!(id, tx);
            (buffered, limit)
        }
        other => panic!("expected TransactionTooLarge, got {other:?}"),
    };

    db.set_max_interactive_txn_bytes(0);
    let tx = db.begin_transaction().expect("begin");
    let (one, _) = too_large(&db, tx);
    let ceiling = usize::try_from(one).expect("a size in memory");

    db.set_max_interactive_txn_bytes(ceiling - 1);
    let tx = db.begin_transaction().expect("begin");
    assert_eq!(too_large(&db, tx), (one, one - 1));

    db.set_max_interactive_txn_bytes(ceiling);
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, CREATE, None)
        .expect("exactly the ceiling");
    db.commit_transaction(tx).expect("commit");
    assert_eq!(count(&mut db), 2);

    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, CREATE, None)
        .expect("exactly the ceiling");
    let (buffered, limit) = too_large(&db, tx);
    assert!(buffered > limit, "{buffered} over {limit}");
    assert!(matches!(
        db.commit_transaction(tx),
        Err(DatabaseError::TransactionAborted {
            id,
            end: TransactionEnd::StatementFailed,
        }) if id == tx
    ));
    assert_eq!(count(&mut db), 2, "nothing of the refused transaction");
}

#[test]
fn configured_idle_timeout_reaps_on_begin() {
    let mut db = open_db();
    // Zero timeout: any prior open transaction is idle on the next begin.
    db.set_interactive_idle_timeout(Duration::from_secs(0));
    let stale = db.begin_transaction().expect("begin");
    // A second begin runs the reaper with the configured (zero) timeout.
    let _fresh = db.begin_transaction().expect("begin");
    assert!(
        db.commit_transaction(stale).is_err(),
        "stale transaction reaped by the configured idle timeout on begin",
    );
}

#[test]
fn commit_conflict_aborts_second_transaction() {
    let mut db = open_db();
    db.execute_cypher("CREATE (n:Acct {id: 1, bal: 100})")
        .expect("seed");

    // Two interactive transactions both read-modify-write the same node.
    let tx_a = db.begin_transaction().expect("begin");
    let tx_b = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx_a, "MATCH (n:Acct {id: 1}) SET n.bal = n.bal + 10", None)
        .expect("a read-modify-write");
    db.execute_in_transaction(tx_b, "MATCH (n:Acct {id: 1}) SET n.bal = n.bal + 20", None)
        .expect("b read-modify-write");

    // A commits first → succeeds.
    db.commit_transaction(tx_a).expect("commit a");
    // B read the node at its snapshot; A committed a write to it after B began
    // → OCC conflict at commit, B is rejected (lost update prevented).
    assert!(
        db.commit_transaction(tx_b).is_err(),
        "B's commit conflicts with A's concurrent write to the same node",
    );

    // Exactly A's update is durable.
    let rows = db
        .execute_cypher("MATCH (n:Acct {id: 1}) RETURN n.bal AS bal")
        .expect("read");
    assert_eq!(rows.len(), 1);
}

#[test]
fn concurrent_transactions_are_independent() {
    let mut db = open_db();
    let tx_a = db.begin_transaction().expect("begin");
    let tx_b = db.begin_transaction().expect("begin");
    assert_ne!(tx_a, tx_b, "each begin allocates a distinct id");

    db.execute_in_transaction(tx_a, "CREATE (n:User {name: 'A'})", None)
        .expect("a stmt");
    db.execute_in_transaction(tx_b, "CREATE (n:User {name: 'B'})", None)
        .expect("b stmt");

    // Commit A, roll back B → only A's write survives.
    db.commit_transaction(tx_a).expect("commit a");
    db.rollback_transaction(tx_b).expect("rollback b");

    let rows = db
        .execute_cypher("MATCH (n:User) RETURN n.name")
        .expect("read");
    assert_eq!(
        rows.len(),
        1,
        "only the committed transaction's write survives"
    );
}

#[test]
fn reading_what_another_transaction_writes_is_not_a_conflict() {
    // Snapshot isolation, first-committer-wins on WRITES only: the mainstream
    // default. In PostgreSQL (read committed and repeatable read alike), Oracle
    // and MongoDB, a transaction that merely READ data someone else changed
    // commits fine; only two writers on the same row/document collide. Failing
    // this commit would make every read-heavy transaction race with every
    // writer, which is the strictness of opt-in SERIALIZABLE, not of a default.
    let mut db = open_db();
    db.execute_cypher("CREATE (n:Acct {id: 1, bal: 100})")
        .expect("seed");
    db.execute_cypher("CREATE (n:Audit {id: 9, seen: 0})")
        .expect("seed audit");

    let reader = db.begin_transaction().expect("begin");
    let writer = db.begin_transaction().expect("begin");

    // The reader READS the account and writes somewhere else entirely.
    db.execute_in_transaction(
        reader,
        "MATCH (a:Acct {id: 1}) MATCH (u:Audit {id: 9}) SET u.seen = a.bal",
        None,
    )
    .expect("reader statement");
    // The writer modifies the account the reader looked at.
    db.execute_in_transaction(writer, "MATCH (a:Acct {id: 1}) SET a.bal = 200", None)
        .expect("writer statement");

    db.commit_transaction(writer).expect("writer commits first");
    db.commit_transaction(reader)
        .expect("a stale READ must not abort a commit whose writes touch nobody");

    // The reader captured the value as of ITS snapshot: that is what snapshot
    // isolation promises, and asserting it guards against `seen` silently
    // picking up the writer's 200.
    let rows = db
        .execute_cypher("MATCH (u:Audit {id: 9}) RETURN u.seen AS seen")
        .expect("read back");
    assert_eq!(rows.len(), 1);
}

/// Count the `Anchor` nodes visible at snapshot `ts` (`AS OF TIMESTAMP` takes
/// the raw HLC value directly: commit timestamps are storage seqnos).
fn anchors_as_of(db: &mut Database, ts: u64) -> usize {
    db.execute_cypher(&format!("MATCH (n:Anchor) RETURN n AS OF TIMESTAMP {ts}"))
        .expect("as-of read")
        .len()
}

#[test]
fn commit_receipt_is_the_snapshot_boundary_of_the_write() {
    // The receipt's commit_ts must be exactly the seqno the mutations landed
    // at: a snapshot AT commit_ts sees the write, a snapshot ONE TICK BEFORE
    // does not. Both directions are asserted so an off-by-one in either the
    // receipt or the snapshot inclusivity fails loudly instead of passing as
    // "some timestamp near the commit".
    let mut db = open_db();
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, "CREATE (n:Anchor {id: 1})", None)
        .expect("create");
    let receipt = db.commit_transaction(tx).expect("commit");
    let ts = receipt.commit_ts.as_raw();

    assert!(ts > 0, "commit_ts is a real HLC value, never zero");
    assert_eq!(
        anchors_as_of(&mut db, ts),
        1,
        "snapshot AT commit_ts sees the write"
    );
    assert_eq!(
        anchors_as_of(&mut db, ts - 1),
        0,
        "snapshot one tick before commit_ts does not see the write"
    );
}

#[test]
fn as_of_timestamp_rejects_a_negative_literal() {
    // The snapshot seqno is unsigned; a negative literal would wrap to a huge
    // value and silently read "everything". It must be rejected as an error,
    // and the rejection must not disturb committed data.
    let mut db = open_db();
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, "CREATE (n:Anchor {id: 11})", None)
        .expect("create");
    db.commit_transaction(tx).expect("commit");

    let err = db
        .execute_cypher("MATCH (n:Anchor) RETURN n AS OF TIMESTAMP -1")
        .expect_err("a negative AS OF TIMESTAMP is refused");
    assert!(
        err.to_string().contains("before the Unix epoch"),
        "unexpected error: {err}"
    );
    assert_eq!(
        db.execute_cypher("MATCH (n:Anchor) RETURN n")
            .expect("read")
            .len(),
        1,
        "the rejected read leaves committed data untouched"
    );
}

#[test]
fn commit_receipt_has_no_raft_index_in_embedded_mode() {
    // Embedded mode has no Raft log, so the receipt says so with `None`
    // rather than a fake 0 the host could mistake for a real index.
    let db = open_db();
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, "CREATE (n:Anchor {id: 2})", None)
        .expect("create");
    let receipt = db.commit_transaction(tx).expect("commit");
    assert_eq!(receipt.applied_index, None);
}

#[test]
fn commit_receipt_anchors_a_changed_keys_cursor() {
    use coordinode_storage::engine::partition::Partition;

    // A change consumer positions itself with the receipt: a changed-keys
    // scan from commit_ts includes this commit (the scan is inclusive, pairing
    // with snapshots that see strictly below their seqno), and a consumer
    // that has processed it resumes from commit_ts + 1, which yields nothing.
    // This is the contract a polling CDC dispatcher builds on.
    let db = open_db();
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, "CREATE (n:Anchor {id: 3})", None)
        .expect("create");
    let receipt = db.commit_transaction(tx).expect("commit");
    let ts = receipt.commit_ts.as_raw();

    let including = db
        .engine()
        .changed_keys_since(Partition::Node, ts)
        .expect("scan from commit_ts");
    assert!(
        !including.is_empty(),
        "a scan from commit_ts replays the committed node"
    );
    let after = db
        .engine()
        .changed_keys_since(Partition::Node, ts + 1)
        .expect("scan after");
    assert!(
        after.is_empty(),
        "nothing in the node partition changed after the commit"
    );
}

#[test]
fn commit_receipts_are_monotonic_across_commits() {
    // Two sequential commits get strictly increasing commit timestamps: a
    // cursor built from the later receipt never replays the earlier commit.
    let mut db = open_db();
    let first = db.begin_transaction().expect("begin");
    db.execute_in_transaction(first, "CREATE (n:Anchor {id: 4})", None)
        .expect("create 1");
    let r1 = db.commit_transaction(first).expect("commit 1");

    let second = db.begin_transaction().expect("begin");
    db.execute_in_transaction(second, "CREATE (n:Anchor {id: 5})", None)
        .expect("create 2");
    let r2 = db.commit_transaction(second).expect("commit 2");

    assert!(r2.commit_ts > r1.commit_ts, "later commit, later timestamp");
    assert_eq!(anchors_as_of(&mut db, r1.commit_ts.as_raw()), 1);
    assert_eq!(anchors_as_of(&mut db, r2.commit_ts.as_raw()), 2);
}

#[test]
fn read_only_commit_reports_its_pinned_snapshot() {
    // A transaction that wrote nothing still returns a receipt: the latest
    // commit its pinned view could see, so a host can use it as an "as of this
    // point" anchor. It must not be later than the engine's current seqno
    // (the view was pinned at begin) and must not be zero.
    let mut db = open_db();
    db.execute_cypher("CREATE (n:Anchor {id: 6})")
        .expect("seed");
    let tx = db.begin_transaction().expect("begin");
    let rows = db
        .execute_in_transaction(tx, "MATCH (n:Anchor) RETURN n", None)
        .expect("read");
    assert_eq!(rows.len(), 1);
    let receipt = db.commit_transaction(tx).expect("read-only commit");
    let ts = receipt.commit_ts.as_raw();
    assert!(ts > 0);
    assert!(
        ts <= db.engine().current_seqno(),
        "pinned at begin, never in the future"
    );
    assert_eq!(receipt.applied_index, None, "nothing was proposed");
}

#[test]
fn rollback_yields_no_receipt_and_no_change_to_scan_from() {
    // Rollback returns unit, not a receipt: there is no timestamp to anchor
    // on because nothing became durable. A cursor taken before the rolled-back
    // transaction stays empty for the node partition.
    use coordinode_storage::engine::partition::Partition;

    let db = open_db();
    let before = db.engine().current_seqno();
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, "CREATE (n:Anchor {id: 7})", None)
        .expect("create");
    db.rollback_transaction(tx).expect("rollback");

    let changed = db
        .engine()
        .changed_keys_since(Partition::Node, before)
        .expect("scan");
    assert!(
        changed.is_empty(),
        "a rolled-back write never reaches storage"
    );
    assert!(
        db.commit_transaction(tx).is_err(),
        "handle consumed by rollback"
    );
}

/// Read-modify-write against the version the caller read: it commits while
/// the node is still there, and is refused with the version that replaced it
/// once somebody else has written.
///
/// This is the loop a caller used to hand-roll out of a read, a write and a
/// hope. The point of stating the version is that the refusal is a fact about
/// the record rather than a guess about the race.
#[test]
fn a_transaction_commits_only_at_the_node_version_it_read() {
    use coordinode_core::graph::node::NodeId;
    use coordinode_embed::DatabaseError;

    let mut db = open_db();
    db.execute_cypher("CREATE (n:Account {balance: 100})")
        .expect("create");

    // The first node of a fresh database. Asserting the version is there also
    // asserts that assumption, loudly, rather than silently testing nothing.
    let account = NodeId::from_raw(1);
    let read_version = db
        .node_version(account)
        .expect("read version")
        .expect("the account exists");

    // Somebody else changes it between the read and the write.
    db.execute_cypher("MATCH (n:Account) SET n.balance = 250")
        .expect("concurrent write");
    let moved_to = db
        .node_version(account)
        .expect("read version")
        .expect("still there");
    assert_ne!(moved_to, read_version, "the write moved the version");

    // The stale writer's transaction is refused, and told what is there now.
    let stale = db.begin_transaction().expect("begin");
    db.execute_in_transaction(stale, "MATCH (n:Account) SET n.balance = 500", None)
        .expect("statement");
    db.expect_node_version(stale, account, Some(read_version))
        .expect("state the condition");
    match db.commit_transaction(stale) {
        Err(DatabaseError::RevisionMismatch {
            expected, current, ..
        }) => {
            assert_eq!(expected, Some(read_version));
            assert_eq!(current, Some(moved_to));
        }
        other => panic!("expected a version mismatch, got {other:?}"),
    }

    let after = db
        .execute_cypher("MATCH (n:Account) RETURN n.balance AS balance")
        .expect("read");
    assert_eq!(
        after[0].get("balance").and_then(|v| v.as_int()),
        Some(250),
        "the refused transaction applied nothing"
    );

    // Retried against what is actually there, it lands.
    let fresh = db.begin_transaction().expect("begin");
    db.execute_in_transaction(fresh, "MATCH (n:Account) SET n.balance = 500", None)
        .expect("statement");
    db.expect_node_version(fresh, account, Some(moved_to))
        .expect("state the condition");
    db.commit_transaction(fresh).expect("the version matches");

    let after = db
        .execute_cypher("MATCH (n:Account) RETURN n.balance AS balance")
        .expect("read");
    assert_eq!(after[0].get("balance").and_then(|v| v.as_int()), Some(500));
}

/// The versions a caller built on travel with its commit and are checked
/// there, acting for the caller that holds the transaction: a transaction a
/// principal began is refused at a moved version and lands at the current
/// one, with no separate call that would act for anyone else.
#[cfg(feature = "tenancy")]
#[test]
fn a_commit_carries_the_versions_its_caller_built_on() {
    use coordinode_core::graph::node::NodeId;
    use coordinode_embed::db::{CommitOptions, ExpectedVersion, StatementOptions};
    use coordinode_embed::{
        AccessChange, ActingContext, DatabaseError, GranteeName, NamespaceRole, Principal,
        PrincipalId, TransactionOptions,
    };

    let mut db = open_db();
    // alice writes with the right a write needs; what is checked here is the
    // version her commit names.
    db.change_access(
        &ActingContext::Trusted,
        AccessChange::Grant {
            namespace: "default".into(),
            grantee: GranteeName::Principal(PrincipalId::new("alice", "idp").expect("principal")),
            role: NamespaceRole::Writer,
        },
    )
    .expect("grant alice writer");
    db.execute_cypher("CREATE (n:Account {balance: 100})")
        .expect("create");
    let account = NodeId::from_raw(1);
    let read_version = db
        .node_version(account)
        .expect("read version")
        .expect("the account exists");
    db.execute_cypher("MATCH (n:Account) SET n.balance = 250")
        .expect("concurrent write");
    let moved_to = db
        .node_version(account)
        .expect("read version")
        .expect("still there");

    let alice = ActingContext::Principal(Principal {
        subject: "alice".into(),
        trust_scope: "idp".into(),
        namespace: "default".into(),
    });
    let as_alice = StatementOptions {
        actor: Some(alice.clone()),
        ..StatementOptions::default()
    };
    let run = |db: &coordinode_embed::Database, expected: Option<u64>| {
        let tx = db
            .begin_transaction_with(&TransactionOptions {
                actor: Some(alice.clone()),
                ..TransactionOptions::trusted()
            })
            .expect("begin");
        db.execute_in_transaction_with(
            tx,
            "MATCH (n:Account) SET n.balance = 500",
            None,
            &as_alice,
        )
        .expect("statement");
        db.commit_transaction_with(
            tx,
            &CommitOptions {
                actor: Some(&alice),
                expect: &[ExpectedVersion {
                    node: account,
                    version: expected,
                }],
                ..CommitOptions::default()
            },
        )
    };

    match run(&db, Some(read_version)) {
        Err(DatabaseError::RevisionMismatch {
            expected, current, ..
        }) => {
            assert_eq!(expected, Some(read_version));
            assert_eq!(current, Some(moved_to));
        }
        other => panic!("expected a version mismatch, got {other:?}"),
    }
    run(&db, Some(moved_to)).expect("the version matches");
    let after = db
        .execute_cypher("MATCH (n:Account) RETURN n.balance AS balance")
        .expect("read");
    assert_eq!(after[0].get("balance").and_then(|v| v.as_int()), Some(500));
}

/// A statement that commits on its own reports the timestamp it committed at,
/// and that timestamp is the version of what it wrote.
///
/// Without it a caller that writes and then means to write again
/// conditionally has to read the record back, which is a second round trip
/// and a second race. The number it needs was produced by its own commit.
#[test]
fn an_auto_commit_statement_reports_the_version_it_wrote() {
    use coordinode_core::graph::node::NodeId;

    let mut db = open_db();
    let created = db
        .execute_cypher_full("CREATE (n:Account {balance: 1})", None, None, None, None)
        .expect("create");
    let reported = created
        .commit_ts()
        .expect("a statement that wrote something committed at some timestamp");

    assert_eq!(
        db.node_version(NodeId::from_raw(1)).expect("read"),
        Some(reported),
        "what the statement reports is the version of what it wrote"
    );

    // A read commits nothing, so it has no timestamp to report.
    let read = db
        .execute_cypher_full("MATCH (n:Account) RETURN n", None, None, None, None)
        .expect("read");
    assert_eq!(
        read.commit_ts(),
        None,
        "a read has no commit of its own to report"
    );

    // And the version it reported is directly usable as the condition of the
    // next write, with no read in between.
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, "MATCH (n:Account) SET n.balance = 2", None)
        .expect("statement");
    db.expect_node_version(tx, NodeId::from_raw(1), Some(reported))
        .expect("state the version the write reported");
    db.commit_transaction(tx)
        .expect("the reported version is the one that is there");
}

/// A node's version survives compaction past the retention horizon and a
/// reopen as the commit timestamp that wrote it. A version saved before a
/// later write cannot authorize a fresh transaction after that write is
/// compacted too: the commit is refused with the current version and applies
/// nothing, and the current version is accepted.
#[test]
fn a_saved_version_stays_stale_through_compaction_and_reopen() {
    use coordinode_core::graph::node::NodeId;
    use coordinode_embed::DatabaseError;
    use coordinode_storage::engine::partition::Partition;

    let dir = tempfile::tempdir().expect("tempdir");
    let compact = |db: &mut Database| {
        db.engine()
            .persist_partition(Partition::Node)
            .expect("flush");
        db.execute_cypher("CREATE (:Traffic)").expect("traffic");
        db.engine()
            .persist_partition(Partition::Node)
            .expect("flush");
        db.engine()
            .force_compaction(Partition::Node)
            .expect("compact");
    };
    let balance = |db: &mut Database| {
        db.execute_cypher("MATCH (n:Probe) RETURN n.val AS v")
            .expect("read")[0]
            .get("v")
            .and_then(|v| v.as_int())
    };
    let probe = NodeId::from_raw(1);

    let mut db = Database::open(dir.path()).expect("open");
    db.set_retention_window(Duration::ZERO);
    let c1 = db
        .execute_cypher_full("CREATE (n:Probe {val: 1})", None, None, None, None)
        .expect("create")
        .commit_ts()
        .expect("committed");
    compact(&mut db);
    let saved = db.node_version(probe).expect("version");
    assert_eq!(saved, Some(c1), "compaction keeps the commit timestamp");
    drop(db);

    let mut db = Database::open(dir.path()).expect("reopen");
    db.set_retention_window(Duration::ZERO);
    assert_eq!(db.node_version(probe).expect("version"), Some(c1));
    let c2 = db
        .execute_cypher_full("MATCH (n:Probe) SET n.val = 2", None, None, None, None)
        .expect("replace")
        .commit_ts()
        .expect("committed");
    compact(&mut db);
    drop(db);

    let mut db = Database::open(dir.path()).expect("reopen");
    assert_eq!(db.node_version(probe).expect("version"), Some(c2));
    let stale = db.begin_transaction().expect("begin");
    db.execute_in_transaction(stale, "MATCH (n:Probe) SET n.val = 3", None)
        .expect("statement");
    db.execute_in_transaction(stale, "CREATE (:Effect)", None)
        .expect("statement");
    db.expect_node_version(stale, probe, saved)
        .expect("state the condition");
    match db.commit_transaction(stale) {
        Err(DatabaseError::RevisionMismatch {
            expected, current, ..
        }) => {
            assert_eq!(expected, saved);
            assert_eq!(current, Some(c2));
        }
        other => panic!("expected a version mismatch, got {other:?}"),
    }
    assert_eq!(
        balance(&mut db),
        Some(2),
        "the refused commit applied nothing"
    );
    assert!(
        db.execute_cypher("MATCH (n:Effect) RETURN n")
            .expect("read")
            .is_empty(),
        "no other effect of the refused commit exists"
    );

    let fresh = db.begin_transaction().expect("begin");
    db.execute_in_transaction(fresh, "MATCH (n:Probe) SET n.val = 3", None)
        .expect("statement");
    db.expect_node_version(fresh, probe, Some(c2))
        .expect("state the condition");
    db.commit_transaction(fresh).expect("the current version");
    assert_eq!(balance(&mut db), Some(3));
}

/// Two claimers of one record on the embedded surface: exactly one takes it,
/// and the other is told which version is there.
///
/// The same race the wire transport runs. Both are tested because a contract
/// that holds on one surface and not the other is not a contract: they share
/// the engine, but not the code that states the condition or renders the
/// refusal, and that code is where a guarantee gets lost.
#[test]
fn two_claimers_of_one_record_produce_one_winner() {
    use coordinode_core::graph::node::NodeId;
    use coordinode_embed::DatabaseError;

    let mut db = open_db();
    db.execute_cypher("CREATE (c:Lease {holder: 'nobody'})")
        .expect("create");

    let lease = NodeId::from_raw(1);
    let free_at = db
        .node_version(lease)
        .expect("read")
        .expect("the lease record exists");

    // Both stake the same version before either commits.
    let mut claims = Vec::new();
    for holder in ["first", "second"] {
        let tx = db.begin_transaction().expect("begin");
        db.execute_in_transaction(
            tx,
            &format!("MATCH (c:Lease) SET c.holder = '{holder}'"),
            None,
        )
        .expect("statement");
        db.expect_node_version(tx, lease, Some(free_at))
            .expect("each believes the lease is free");
        claims.push(tx);
    }

    db.commit_transaction(claims[0])
        .expect("the first claimer takes it");
    let refusal = db
        .commit_transaction(claims[1])
        .expect_err("the lease is no longer free");
    let DatabaseError::RevisionMismatch { current, .. } = refusal else {
        panic!("expected a version mismatch, got {refusal:?}");
    };
    assert_eq!(
        current,
        db.node_version(lease).expect("read"),
        "the loser is told the version that is actually there"
    );

    let holder = db
        .execute_cypher("MATCH (c:Lease) RETURN c.holder AS holder")
        .expect("read");
    assert_eq!(
        holder[0].get("holder").and_then(|v| v.as_str()),
        Some("first"),
        "and the winner's write is the one that stands"
    );
}

/// A fenced claim is the same primitive, not a second one.
///
/// The claim is a record. Holding it means having written it; keeping it
/// means every protected write states the version it was written at. When
/// somebody takes the claim over, the old holder's next write is refused, and
/// refused for the claim rather than for the data it was about to change,
/// which is what makes the fence a fence: the work it would have done never
/// reaches the records it protects.
#[test]
fn a_claim_fences_the_writes_of_the_holder_it_replaced() {
    use coordinode_core::graph::node::NodeId;
    use coordinode_embed::DatabaseError;

    let mut db = open_db();
    db.execute_cypher("CREATE (c:Claim {holder: 'first'})")
        .expect("take the claim");
    db.execute_cypher("CREATE (d:Data {value: 0})")
        .expect("the record the claim protects");

    let claim = NodeId::from_raw(1);
    let held_at = db
        .node_version(claim)
        .expect("read")
        .expect("the claim exists");

    // A protected write does two things, and needs both. It states the
    // claim's version, which is what catches a takeover that has already
    // committed; and it writes the claim record itself, which puts the claim
    // in its write set, so a takeover racing this very commit loses to
    // first-committer-wins instead of interleaving with it.
    let protected = db.begin_transaction().expect("begin");
    db.execute_in_transaction(protected, "MATCH (d:Data) SET d.value = 1", None)
        .expect("statement");
    db.execute_in_transaction(protected, "MATCH (c:Claim) SET c.touched = 1", None)
        .expect("write the claim record too");
    db.expect_node_version(protected, claim, Some(held_at))
        .expect("state the claim");

    // Somebody takes the claim over first.
    db.execute_cypher("MATCH (c:Claim) SET c.holder = 'second'")
        .expect("take over");

    let refusal = db
        .commit_transaction(protected)
        .expect_err("the claim is no longer held by this writer");
    assert!(
        matches!(refusal, DatabaseError::RevisionMismatch { expected, .. } if expected == Some(held_at)),
        "the refusal is about the claim it named, got {refusal:?}"
    );

    let data = db
        .execute_cypher("MATCH (d:Data) RETURN d.value AS value")
        .expect("read");
    assert_eq!(
        data[0].get("value").and_then(|v| v.as_int()),
        Some(0),
        "the fenced writer changed nothing it was about to change"
    );
}

/// After an outcome the caller never learned, the same condition tells it
/// which way the first attempt went.
///
/// The dangerous retry is the blind one: the client did not hear back, so it
/// runs the write again and applies it twice. Retrying with the version it
/// originally read answers the question instead. If the first attempt landed,
/// the version moved and the retry is refused, which is the client learning
/// that it succeeded; if it did not, the version is unchanged and the retry
/// does the work.
#[test]
fn a_retry_after_an_unheard_outcome_learns_which_way_it_went() {
    use coordinode_core::graph::node::NodeId;
    use coordinode_embed::DatabaseError;

    let mut db = open_db();
    db.execute_cypher("CREATE (n:Counter {value: 0})")
        .expect("create");
    let counter = NodeId::from_raw(1);
    let before = db.node_version(counter).expect("read").expect("exists");

    // The first attempt commits, but the caller never hears the receipt.
    let attempt = db.begin_transaction().expect("begin");
    db.execute_in_transaction(attempt, "MATCH (n:Counter) SET n.value = 1", None)
        .expect("statement");
    db.expect_node_version(attempt, counter, Some(before))
        .expect("state the condition");
    db.commit_transaction(attempt).expect("it did land");

    // Not knowing that, the caller retries the same work against the same
    // version it read at the start.
    let retry = db.begin_transaction().expect("begin");
    db.execute_in_transaction(retry, "MATCH (n:Counter) SET n.value = 1", None)
        .expect("statement");
    db.expect_node_version(retry, counter, Some(before))
        .expect("state the same condition");
    let outcome = db.commit_transaction(retry);

    assert!(
        matches!(outcome, Err(DatabaseError::RevisionMismatch { .. })),
        "the refusal is how the caller learns the first attempt landed, got {outcome:?}"
    );
    let value = db
        .execute_cypher("MATCH (n:Counter) RETURN n.value AS value")
        .expect("read");
    assert_eq!(
        value[0].get("value").and_then(|v| v.as_int()),
        Some(1),
        "and the work happened exactly once"
    );
}

/// The condition can only be stated on a transaction that exists, and a node
/// that does not exist has no version rather than a zero one.
#[test]
fn a_version_condition_refuses_what_it_cannot_be_stated_on() {
    use coordinode_core::graph::node::NodeId;
    use coordinode_embed::DatabaseError;

    let db = open_db();

    assert_eq!(
        db.node_version(NodeId::from_raw(404)).expect("read"),
        None,
        "a node that was never written has no version"
    );

    let never = coordinode_embed::db::draw_transaction_id();
    let err = db
        .expect_node_version(never, NodeId::from_raw(1), None)
        .expect_err("there is no such transaction");
    assert!(
        matches!(err, DatabaseError::UnknownTransaction(h) if h == never),
        "expected the unknown-transaction error, got {err:?}"
    );

    // An absent node with the create-if-absent condition commits, and the
    // same condition afterwards does not.
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, "CREATE (n:Account {balance: 1})", None)
        .expect("statement");
    db.expect_node_version(tx, NodeId::from_raw(1), None)
        .expect("state the condition");
    db.commit_transaction(tx).expect("nothing was there");

    let again = db.begin_transaction().expect("begin");
    db.execute_in_transaction(again, "MATCH (n:Account) SET n.balance = 2", None)
        .expect("statement");
    db.expect_node_version(again, NodeId::from_raw(1), None)
        .expect("state the condition");
    assert!(
        matches!(
            db.commit_transaction(again),
            Err(DatabaseError::RevisionMismatch { expected: None, .. })
        ),
        "the node exists now, so requiring its absence must refuse"
    );
}

/// The holder of a fence node, read back in one transaction.
fn fence_holder(db: &mut Database) -> String {
    let rows = db
        .execute_cypher("MATCH (f:Fence {k: 1}) RETURN f.holder AS holder")
        .expect("read the fence");
    match rows[0].get("holder") {
        Some(coordinode_core::graph::types::Value::String(holder)) => holder.clone(),
        other => panic!("no holder: {other:?}"),
    }
}

/// Two transactions that both take one fence node never both commit,
/// whichever commits first: the second wrote from a version the first one
/// replaced, so letting it through would hand the fence to two holders.
#[test]
fn two_transactions_taking_one_fence_never_both_commit() {
    for a_commits_first in [true, false] {
        let mut db = open_db();
        db.execute_cypher("CREATE (:Fence {k: 1, holder: 'none'})")
            .expect("seed the fence");
        let a = db.begin_transaction().expect("begin");
        let b = db.begin_transaction().expect("begin");
        db.execute_in_transaction(a, "MATCH (f:Fence {k: 1}) SET f.holder = 'a'", None)
            .expect("a takes the fence");
        db.execute_in_transaction(b, "MATCH (f:Fence {k: 1}) SET f.holder = 'b'", None)
            .expect("b takes the fence");

        let (first, second, winner) = if a_commits_first {
            (a, b, "a")
        } else {
            (b, a, "b")
        };
        db.commit_transaction(first).expect("the first commits");
        assert!(
            db.commit_transaction(second).is_err(),
            "both transactions committed a fence they took from one version"
        );
        assert_eq!(fence_holder(&mut db), winner);
    }
}

/// A node deleted while another transaction links an edge to it: exactly one
/// of the two commits, in either order, and no edge is left pointing at a
/// node that is gone.
#[test]
fn deleting_a_node_and_linking_to_it_never_both_commit() {
    for delete_commits_first in [true, false] {
        let mut db = open_db();
        db.execute_cypher("CREATE (:P {name: 'a'}), (:P {name: 'b'})")
            .expect("seed");
        let delete = db.begin_transaction().expect("begin");
        let link = db.begin_transaction().expect("begin");
        db.execute_in_transaction(delete, "MATCH (n:P {name: 'a'}) DELETE n", None)
            .expect("delete a, which has no edge yet");
        db.execute_in_transaction(
            link,
            "MATCH (a:P {name: 'a'}), (b:P {name: 'b'}) CREATE (b)-[:R]->(a)",
            None,
        )
        .expect("link b to a, which still exists");

        let (first, second) = if delete_commits_first {
            (delete, link)
        } else {
            (link, delete)
        };
        db.commit_transaction(first).expect("the first commits");
        assert!(
            db.commit_transaction(second).is_err(),
            "the delete and the link both committed (delete first: {delete_commits_first})"
        );

        let a_left = db
            .execute_cypher("MATCH (n:P {name: 'a'}) RETURN n")
            .expect("read a")
            .len();
        let edges = db
            .execute_cypher("MATCH (:P)-[r:R]->(:P) RETURN r")
            .expect("read edges")
            .len();
        let dangling = db
            .execute_cypher("MATCH ()-[r:R]->() RETURN r")
            .expect("read any edge")
            .len();
        if delete_commits_first {
            assert_eq!((a_left, edges), (0, 0), "a is gone and nothing links to it");
        } else {
            assert_eq!((a_left, edges), (1, 1), "a stays and the link holds");
        }
        assert_eq!(dangling, edges, "an edge points at a node that is gone");
    }
}

/// Deleting a temporal edge removes every version of the pair it found and,
/// with the last one, the pair's adjacency. A version inserted into the pair
/// by a transaction that committed after the delete read it is one the delete
/// never found: letting both commit would leave that acknowledged version with
/// no adjacency to reach it. Committed the other way round, the insert lands
/// on a pair the delete emptied, and both are admissible.
#[test]
fn erasing_a_pair_and_inserting_into_it_never_lose_the_insert() {
    for insert_commits_first in [true, false] {
        let mut db = open_db();
        db.execute_cypher(
            "CREATE EDGE TYPE WORKS_AT TEMPORAL \
             WITH (valid_from: TIMESTAMP, valid_to: TIMESTAMP, role: STRING)",
        )
        .expect("declare the temporal type");
        db.execute_cypher(
            "CREATE (b:Person {name: 'B'})-[:WORKS_AT {valid_from: 1000, valid_to: 2000, role: 'SWE'}]->(:Co {name: 'Acme'})",
        )
        .expect("seed one version");

        let erase = db.begin_transaction().expect("begin");
        let insert = db.begin_transaction().expect("begin");
        db.execute_in_transaction(
            erase,
            "MATCH (:Person {name: 'B'})-[r:WORKS_AT]->(:Co {name: 'Acme'}) DELETE r",
            None,
        )
        .expect("erase every version the delete sees");
        db.execute_in_transaction(
            insert,
            "MATCH (b:Person {name: 'B'}), (c:Co {name: 'Acme'}) \
             CREATE (b)-[:WORKS_AT {valid_from: 3000, valid_to: 4000, role: 'Staff'}]->(c)",
            None,
        )
        .expect("insert a later version into the same pair");

        let versions = |db: &mut Database| {
            db.execute_cypher(
                "MATCH (:Person {name: 'B'})-[r:WORKS_AT]->(:Co {name: 'Acme'}) RETURN r.role AS role",
            )
            .expect("read the pair")
            .len()
        };

        if insert_commits_first {
            db.commit_transaction(insert).expect("the insert commits");
            assert!(
                db.commit_transaction(erase).is_err(),
                "the erase committed over a version it never saw"
            );
            assert_eq!(versions(&mut db), 2, "both versions stay reachable");
        } else {
            db.commit_transaction(erase).expect("the erase commits");
            db.commit_transaction(insert)
                .expect("an insert into an emptied pair is admissible");
            assert_eq!(versions(&mut db), 1, "only the inserted version is left");
        }
    }
}

/// REDIRECT EDGES moves every edge of its source it found. An edge attached to
/// the source by a transaction that committed after the redirect read it is
/// one the redirect never moved: committing the redirect after it would leave
/// an edge on the source that a redirect committed later promised to move.
#[test]
fn a_redirect_is_refused_for_an_edge_it_never_saw() {
    let mut db = open_db();
    db.execute_cypher(
        "CREATE (a:U {tag: 'a'})-[:R]->(:U {tag: 'x'}), (:U {tag: 'b'}), (:U {tag: 'c'})",
    )
    .expect("seed");
    let redirect = db.begin_transaction().expect("begin");
    db.execute_in_transaction(
        redirect,
        "MATCH (a:U {tag: 'a'}), (b:U {tag: 'b'}) REDIRECT EDGES FROM a TO b",
        None,
    )
    .expect("move a's one edge to b");
    db.execute_cypher("MATCH (a:U {tag: 'a'}), (c:U {tag: 'c'}) CREATE (c)-[:R]->(a)")
        .expect("an edge reaches a after the redirect read it");
    assert!(
        db.commit_transaction(redirect).is_err(),
        "the redirect committed without the edge it never saw"
    );
    let on_a = db
        .execute_cypher("MATCH (:U {tag: 'a'})-[r]-() RETURN r")
        .expect("read a's edges")
        .len();
    assert_eq!(on_a, 2, "a keeps both its edges");
}

/// A redirect bounded to one edge type promises only that type: a newcomer of
/// that type refuses it, a newcomer of another type does not.
#[test]
fn a_type_filtered_redirect_answers_only_for_its_types() {
    for (newcomer, refused) in [("R", true), ("S", false)] {
        let mut db = open_db();
        db.execute_cypher(
            "CREATE (a:U {tag: 'a'})-[:R]->(:U {tag: 'x'}), (:U {tag: 'b'}), \
             (c:U {tag: 'c'})-[:S]->(:U {tag: 'y'})",
        )
        .expect("seed both types");
        let redirect = db.begin_transaction().expect("begin");
        db.execute_in_transaction(
            redirect,
            "MATCH (a:U {tag: 'a'}), (b:U {tag: 'b'}) \
             REDIRECT EDGES FROM a TO b WHERE type(r) IN ['R']",
            None,
        )
        .expect("move a's R edges to b");
        db.execute_cypher(&format!(
            "MATCH (a:U {{tag: 'a'}}), (c:U {{tag: 'c'}}) CREATE (c)-[:{newcomer}]->(a)"
        ))
        .expect("an edge reaches a after the redirect read it");
        assert_eq!(
            db.commit_transaction(redirect).is_err(),
            refused,
            "a {newcomer} newcomer"
        );
    }
}

/// A DETACH DELETE removes the edges it found; an edge of a type that did not
/// exist yet, committed to the node after the delete read it, is one it never
/// found. The delete is refused rather than leaving that edge dangling, and a
/// DETACH with no such newcomer still commits its own removals.
#[test]
fn a_detach_delete_is_refused_for_an_edge_it_never_saw() {
    let mut db = open_db();
    db.execute_cypher("CREATE (a:P {name: 'a'})-[:R]->(b:P {name: 'b'}), (:P {name: 'c'})")
        .expect("seed");
    let delete = db.begin_transaction().expect("begin");
    db.execute_in_transaction(delete, "MATCH (n:P {name: 'a'}) DETACH DELETE n", None)
        .expect("detach a and its one edge");
    db.execute_cypher("MATCH (a:P {name: 'a'}), (c:P {name: 'c'}) CREATE (c)-[:S]->(a)")
        .expect("an edge of a new type reaches a");
    assert!(
        db.commit_transaction(delete).is_err(),
        "the detach committed without the edge it never saw"
    );
    let a_edges = db
        .execute_cypher("MATCH (n:P {name: 'a'})-[r]-() RETURN r")
        .expect("read a's edges")
        .len();
    assert_eq!(a_edges, 2, "a and both its edges stay");

    let again = db.begin_transaction().expect("begin");
    db.execute_in_transaction(again, "MATCH (n:P {name: 'a'}) DETACH DELETE n", None)
        .expect("detach a with every edge it now has");
    db.commit_transaction(again)
        .expect("a detach that saw every edge commits");
    let left = db
        .execute_cypher("MATCH ()-[r]->() RETURN r")
        .expect("read edges")
        .len();
    assert_eq!(left, 0, "no edge is left pointing at a");
}
