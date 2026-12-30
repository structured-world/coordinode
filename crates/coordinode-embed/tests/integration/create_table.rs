//! CREATE TABLE end-to-end: parse -> plan -> execute over real storage.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::graph::types::Value;
use coordinode_embed::db::Database;

use super::backup_tables::trees_of;

/// SQL admission fails before execution, preserving the original row through
/// reopen rather than applying any prefix of a refused update.
#[test]
fn a_sql_structural_refusal_has_no_effect_and_the_database_remains_usable() {
    let dir = tempfile::tempdir().unwrap();
    {
        let db = Database::open(dir.path()).expect("open db");
        db.execute_sql("CREATE TABLE Account (id BIGINT PRIMARY KEY, name VARCHAR(64))")
            .expect("create through SQL");
        db.execute_sql("INSERT INTO Account (id, name) VALUES (1, 'original')")
            .expect("insert");
        let query = format!(
            "UPDATE Account SET name = 'changed' WHERE {}",
            vec!["id = 1"; 128].join(" AND ")
        );
        let error = db.execute_sql(&query).expect_err("refuse before execution");
        assert!(
            error.to_string().contains("SQL structural token limit"),
            "{error}"
        );
        let rows = db
            .execute_sql("SELECT name FROM Account WHERE id = 1")
            .expect("read after refusal");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].get("name"), Some(&Value::String("original".into())));
    }
    let db = Database::open(dir.path()).expect("reopen");
    let rows = db
        .execute_sql("SELECT name FROM Account WHERE id = 1")
        .expect("persisted row");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("name"), Some(&Value::String("original".into())));
}

/// Stack qualification includes the real planner/executor and cache ownership,
/// not just an isolated parse. A boundary expression preserves its exact value.
#[test]
fn an_admitted_sql_chain_executes_on_the_minimum_host_stack() {
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let dir = tempfile::tempdir().unwrap();
            let db = Database::open(dir.path()).expect("open");
            db.execute_sql("CREATE TABLE T (id BIGINT)")
                .expect("create");
            db.execute_sql("INSERT INTO T (id) VALUES (1)")
                .expect("insert");
            let query = format!("SELECT {} AS total FROM T", vec!["1"; 62].join(" + "));
            // SELECT, 61 operators, AS, FROM = 64 structural tokens.
            let rows = db.execute_sql(&query).expect("execute boundary chain");
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].get("total"), Some(&Value::Int(62)));
        })
        .expect("create minimum-stack host thread")
        .join()
        .expect("engine must not panic on the host thread");
}

#[test]
fn create_columnar_table_creates_tree_and_persists_schema() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");

    let rows = db
        .execute_cypher(
            "CREATE TABLE Trade (trade_id BIGINT PRIMARY KEY, symbol STRING NOT NULL, qty INT) \
             STORAGE COLUMNAR",
        )
        .expect("create columnar table");
    assert_eq!(rows.len(), 1);

    // The per-table columnar tree is opened at CREATE TABLE time, under an id
    // that names the declaration.
    let tree = db.engine().table_tree_id("Trade").expect("the tree's id");
    assert_ne!(tree, "Trade");
    assert!(db.engine().columnar_table_tree(&tree).is_some());

    // Re-creating the same table is rejected (schema persisted).
    assert!(
        db.execute_cypher("CREATE TABLE Trade (trade_id BIGINT PRIMARY KEY) STORAGE COLUMNAR")
            .is_err()
    );
}

/// A table with a constraint is not dropped from under it: the constraint
/// would keep its name and its index with nothing to constrain. Once the
/// constraint is dropped, the table drops and the name is free again.
#[test]
fn a_table_with_a_constraint_is_not_dropped_from_under_it() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher("CREATE TABLE Acct (id BIGINT PRIMARY KEY, email STRING)")
        .expect("create table");
    db.execute_cypher("CREATE CONSTRAINT acct_email FOR (a:Acct) REQUIRE a.email IS UNIQUE")
        .expect("constraint");

    let err = db
        .execute_cypher("DROP TABLE Acct")
        .expect_err("the constraint depends on the table");
    assert!(err.to_string().contains("acct_email"), "{err}");
    assert_eq!(db.constraints().expect("constraints").len(), 1);

    db.execute_cypher("DROP CONSTRAINT acct_email")
        .expect("drop constraint");
    db.execute_cypher("DROP TABLE Acct").expect("drop table");
    db.execute_cypher("CREATE TABLE Acct (id BIGINT PRIMARY KEY, email STRING)")
        .expect("the name is free");
    db.execute_cypher("CREATE CONSTRAINT acct_email FOR (a:Acct) REQUIRE a.email IS UNIQUE")
        .expect("so is the constraint name");
}

/// UNIQUE on a column is refused before anything of the table is written, in
/// either layout: no schema, no index, no columnar tree, nothing after a
/// reopen, and the same table without the clause can still be created.
#[test]
fn a_unique_column_is_refused_and_leaves_nothing() {
    for storage in ["ROW", "COLUMNAR"] {
        let dir = tempfile::tempdir().unwrap();
        {
            let mut db = Database::open(dir.path()).expect("open db");
            let err = db
                .execute_cypher(&format!(
                    "CREATE TABLE Acct (id BIGINT PRIMARY KEY, email STRING UNIQUE) \
                     STORAGE {storage}"
                ))
                .expect_err("UNIQUE on a column is refused");
            assert!(err.to_string().contains("UNIQUE"), "{storage}: {err}");
            assert!(trees_of(dir.path(), "Acct").is_empty(), "{storage}");
            assert!(db.label_schemas().expect("labels").is_empty(), "{storage}");
            assert!(
                db.constraints().expect("constraints").is_empty(),
                "{storage}"
            );
        }
        let mut db = Database::open(dir.path()).expect("reopen");
        assert!(trees_of(dir.path(), "Acct").is_empty(), "{storage}");
        assert!(db.label_schemas().expect("labels").is_empty(), "{storage}");
        db.execute_cypher(&format!(
            "CREATE TABLE Acct (id BIGINT PRIMARY KEY, email STRING) STORAGE {storage}"
        ))
        .unwrap_or_else(|e| panic!("{storage}: the name stays free: {e}"));
    }
}

#[test]
fn create_row_table_persists_without_columnar_tree() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");

    db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY, name STRING)")
        .expect("create row table");

    // A ROW table stays on the node path; no columnar tree is created.
    assert!(trees_of(dir.path(), "Account").is_empty());
}

#[test]
fn drop_columnar_table_removes_tree_and_allows_recreate() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");

    db.execute_cypher("CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR")
        .expect("create");
    let first = trees_of(dir.path(), "Trade");
    assert_eq!(first.len(), 1);

    let rows = db.execute_cypher("DROP TABLE Trade").expect("drop");
    assert_eq!(rows.len(), 1);
    // Tree gone, schema tombstoned.
    assert!(trees_of(dir.path(), "Trade").is_empty());

    // The name is free again: re-create succeeds, with a tree of its own.
    db.execute_cypher("CREATE TABLE Trade (id BIGINT PRIMARY KEY) STORAGE COLUMNAR")
        .expect("recreate");
    let second = trees_of(dir.path(), "Trade");
    assert_eq!(second.len(), 1);
    assert_ne!(first, second);
}

/// A columnar table whose L0 crossed the stop threshold refuses the next
/// statement writing it with `WriteBackpressure`, before any of its rows
/// lands, while a write to the graph, judged by the partitions' own
/// verdict, goes through.
#[test]
fn a_stopped_columnar_table_refuses_its_statements_and_not_the_graphs() {
    use coordinode_embed::DatabaseError;
    use coordinode_storage::engine::core::WritePressure;
    let dir = tempfile::tempdir().unwrap();
    let mut config = coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
        coordinode_storage::engine::config::EndpointConfig::new(
            "default",
            dir.path(),
            coordinode_storage::engine::config::Media::Hdd,
            coordinode_storage::engine::config::Durability::Durable,
            coordinode_storage::engine::config::Tier::Warm,
        ),
    ]);
    // The table slows down at its first run and stops at its third. How many
    // runs its tables make is the LSM's layout: it lays L0 out again on every
    // flush, so one table can take it from one run to three. A statement's
    // single table always takes it from none to one, so the slowdown is seen
    // on the way to the stop whatever that layout does.
    config.backpressure.l0_slowdown = 1;
    config.backpressure.l0_stop = 3;
    let verdict_of = |runs: usize| {
        if runs >= 3 {
            WritePressure::Stop
        } else if runs >= 1 {
            WritePressure::Slowdown
        } else {
            WritePressure::None
        }
    };
    // Every statement's rows outgrow the memtable and are flushed as a run
    // of their own, and nothing compacts the runs away.
    config.max_write_buffer_bytes = 4 * 1024;
    config.compaction_workers = 0;
    let mut db = Database::open_with_config(config).expect("open db");
    db.execute_cypher("CREATE TABLE Event (kind STRING, body STRING) STORAGE COLUMNAR")
        .expect("create");
    let event = db.engine().table_tree_id("Event").expect("the tree's id");
    let body = "x".repeat(8 * 1024);
    let insert = format!("CREATE (:Event {{kind: 'tick', body: '{body}'}})");
    let count = |db: &mut Database| {
        db.execute_cypher("MATCH (e:Event) RETURN count(e) AS n")
            .expect("count")[0]
            .get("n")
            .cloned()
    };

    // The partitions' verdict as their own trees give it, from their first
    // levels alone: the table's runs take no part in it. The store's own
    // bookkeeping of the statements writes the schema partition, so this
    // may be more than `None` at these thresholds.
    let own_verdict = |db: &Database| {
        use lsm_tree::AbstractTree;
        coordinode_storage::engine::partition::Partition::all()
            .iter()
            .map(|&p| verdict_of(db.engine().tree(p).expect("tree").l0_run_count()))
            .max_by_key(|w| match w {
                WritePressure::None => 0,
                WritePressure::Slowdown => 1,
                WritePressure::Stop => 2,
            })
            .unwrap_or(WritePressure::None)
    };
    // With the graph's own trees compacted to no pressure, its latched
    // verdict comes back to `None` whatever the table's: the monitor latches
    // it on its next pass.
    let judged_alone = |db: &Database, table: WritePressure| {
        for &p in coordinode_storage::engine::partition::Partition::all() {
            db.engine()
                .force_compaction(p)
                .expect("compact a partition");
        }
        assert_eq!(
            own_verdict(db),
            WritePressure::None,
            "the graph's own trees"
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let own = own_verdict(db);
            if db.engine().write_pressure() == own {
                assert_eq!(db.engine().columnar_write_pressure(&event), table);
                return own;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "with the table at {table:?} the graph's verdict {:?} is not its own {own:?}",
                db.engine().write_pressure()
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    };

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let mut written = 0i64;
    let mut slowed = false;
    // The table's runs once each statement settled: names the step that
    // skipped the slowdown, if one does.
    let mut settled_runs = Vec::new();
    let table_tables = |db: &Database| {
        use lsm_tree::AbstractTree;
        db.engine()
            .columnar_table_tree(&event)
            .expect("the table")
            .table_count()
    };
    while db.engine().columnar_write_pressure(&event) != WritePressure::Stop {
        if !slowed && db.engine().columnar_write_pressure(&event) == WritePressure::Slowdown {
            judged_alone(&db, WritePressure::Slowdown);
            slowed = true;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{written} statements never stopped the table"
        );
        let tables_before = table_tables(&db);
        let landed = match db.execute_cypher(&insert) {
            Ok(_) => {
                written += 1;
                true
            }
            // The verdict latched between the check and the statement.
            Err(DatabaseError::WriteBackpressure) => false,
            Err(e) => panic!("{e}"),
        };
        // The statement's table lands and the monitor latches the verdict its
        // runs give before the next statement, so the slowdown the first
        // table gives is seen before a later one stops the table. Two flushes
        // landing between two of the monitor's passes could skip it otherwise.
        let settle = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            use lsm_tree::AbstractTree;
            let tree = db.engine().columnar_table_tree(&event).expect("the table");
            let runs = tree.l0_run_count();
            let expected = verdict_of(runs);
            // The row outgrows the memtable threshold, so it is flushed as a
            // table of its own, and with compaction off no table goes away:
            // the table count has grown past what it was before the
            // statement. Neither the memtables' counters nor the run count
            // show it: a row was seen in no memtable while its table had not
            // landed yet, and a table disjoint from the run before it joins
            // that run.
            if (!landed || tree.table_count() > tables_before)
                && tree.sealed_memtable_count() == 0
                && db.engine().columnar_write_pressure(&event) == expected
            {
                settled_runs.push(runs);
                break;
            }
            assert!(
                std::time::Instant::now() < settle,
                "at {runs} runs (tables before {tables_before}, landed {landed}, tables {}, active {} B, sealed {}) the table's verdict {:?} is not {expected:?}",
                tree.table_count(),
                tree.active_memtable().size(),
                tree.sealed_memtable_count(),
                db.engine().columnar_write_pressure(&event)
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
    assert!(written >= 3, "{written} statements stopped the table");
    assert_eq!(count(&mut db), Some(Value::Int(written)));

    let refused = db.execute_cypher(&insert);
    assert!(
        matches!(refused, Err(DatabaseError::WriteBackpressure)),
        "the stopped table took the statement: {:?}",
        refused.map(|rows| rows.len())
    );
    assert_eq!(
        count(&mut db),
        Some(Value::Int(written)),
        "no row of it landed"
    );

    assert!(
        slowed,
        "the table never showed its slowdown on the way; runs after each statement: {settled_runs:?}"
    );
    let own = judged_alone(&db, WritePressure::Stop);
    assert_ne!(own, WritePressure::Stop, "the graph's own trees stopped it");
    db.execute_cypher("CREATE (:Plain {x: 1})")
        .expect("the graph is judged by its own verdict");
}

#[test]
fn drop_unknown_table_errors() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    assert!(db.execute_cypher("DROP TABLE Nope").is_err());
}

/// A table without a declared key is keyed by its row id, the way a
/// collection without a custom `_id` is: every insert is a new row, even with
/// identical values, and each row is addressed by its own id.
#[test]
fn a_table_without_a_declared_key_is_keyed_by_its_row_id() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher("CREATE TABLE Event (kind STRING, n INT)")
        .expect("a table needs no declared key");
    db.execute_cypher("CREATE (:Event {kind: 'click', n: 1})")
        .expect("insert 1");
    db.execute_cypher("CREATE (:Event {kind: 'click', n: 1})")
        .expect("an identical row is a second row");

    let rows = db
        .execute_cypher("MATCH (e:Event) RETURN elementId(e) AS id")
        .expect("scan");
    assert_eq!(rows.len(), 2);
    let ids: Vec<&Value> = rows.iter().filter_map(|r| r.get("id")).collect();
    assert_ne!(ids[0], ids[1], "each row has its own id");

    let Value::String(first) = ids[0] else {
        panic!("elementId is a string, got {:?}", ids[0]);
    };
    let by_id = db
        .execute_cypher(&format!(
            "MATCH (e:Event) WHERE elementId(e) = '{first}' RETURN e.n AS n"
        ))
        .expect("lookup by id");
    assert_eq!(by_id.len(), 1, "the row id addresses exactly one row");
}

/// Two keys whose hashes collide are two rows. A key derived from a hash of
/// the key would give both the same row id, and the second insert would
/// silently overwrite the first; the pair below was found by search.
#[test]
fn keys_that_share_a_hash_are_two_rows() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher("CREATE TABLE T (k STRING PRIMARY KEY, v INT)")
        .expect("create");
    db.execute_cypher("CREATE (:T {k: '322c0144ad2e1418', v: 1})")
        .expect("insert first");
    db.execute_cypher("CREATE (:T {k: '1140bd0208eee55b', v: 2})")
        .expect("insert second");

    let rows = db
        .execute_cypher("MATCH (t:T) RETURN t.k AS k, t.v AS v ORDER BY v")
        .expect("scan");
    assert_eq!(rows.len(), 2, "both rows exist");
    assert_eq!(
        rows[0].get("k"),
        Some(&Value::String("322c0144ad2e1418".into()))
    );
    assert_eq!(
        rows[1].get("k"),
        Some(&Value::String("1140bd0208eee55b".into()))
    );
}

/// Inserting a key that already exists fails and leaves the stored row as it
/// was, through either dialect. The error names what went wrong.
#[test]
fn inserting_an_existing_key_fails_and_keeps_the_row() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY, name STRING)")
        .expect("create");
    db.execute_cypher("CREATE (:Account {id: 7, name: 'First'})")
        .expect("insert");

    let err = db
        .execute_cypher("CREATE (:Account {id: 7, name: 'Second'})")
        .expect_err("a second row with the same key");
    assert!(
        err.to_string().contains("already exists"),
        "the error says the key exists: {err}"
    );
    let err = db
        .execute_sql("INSERT INTO Account (id, name) VALUES (7, 'Third')")
        .expect_err("the same through SQL");
    assert!(err.to_string().contains("already exists"), "{err}");

    let rows = db
        .execute_cypher("MATCH (a:Account {id: 7}) RETURN a.name AS name")
        .expect("match");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("name"), Some(&Value::String("First".into())));
}

/// One statement inserting the same key twice fails as a whole: neither row
/// is written.
#[test]
fn a_statement_repeating_a_key_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY)")
        .expect("create");
    let err = db
        .execute_cypher("UNWIND [1, 2, 1] AS i CREATE (:Account {id: i})")
        .expect_err("the key repeats");
    assert!(err.to_string().contains("already exists"), "{err}");
    let rows = db
        .execute_cypher("MATCH (a:Account) RETURN a.id AS id")
        .expect("scan");
    assert!(
        rows.is_empty(),
        "the failed statement wrote nothing: {rows:?}"
    );
}

/// Writers racing on one key: exactly one row results, and every loser is
/// told the key exists.
#[test]
fn concurrent_inserts_of_one_key_leave_one_row() {
    const WRITERS: usize = 8;
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY, w INT)")
        .expect("create");
    let db = &db;
    let outcomes: Vec<Result<(), String>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..WRITERS)
            .map(|w| {
                s.spawn(move || {
                    db.execute_cypher_shared(
                        &format!("CREATE (:Account {{id: 1, w: {w}}})"),
                        None,
                        None,
                        None,
                        None,
                    )
                    .map(|_| ())
                    .map_err(|e| e.to_string())
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(
        outcomes.iter().filter(|o| o.is_ok()).count(),
        1,
        "exactly one writer inserts: {outcomes:?}"
    );
    for err in outcomes.iter().filter_map(|o| o.as_ref().err()) {
        assert!(err.contains("already exists"), "a loser is told why: {err}");
    }
}

/// A deleted row's key is free again; dropping the table frees all of them.
#[test]
fn deleting_a_row_or_dropping_the_table_frees_its_keys() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY, name STRING)")
        .expect("create");
    db.execute_cypher("CREATE (:Account {id: 1, name: 'a'})")
        .expect("insert");
    db.execute_cypher("MATCH (a:Account {id: 1}) DELETE a")
        .expect("delete");
    db.execute_cypher("CREATE (:Account {id: 1, name: 'b'})")
        .expect("the key is free after its row is deleted");

    db.execute_cypher("DROP TABLE Account").expect("drop");
    db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY, name STRING)")
        .expect("recreate");
    assert!(
        db.execute_cypher("MATCH (a:Account) RETURN a")
            .expect("scan")
            .is_empty(),
        "the dropped table's rows went with it"
    );
    db.execute_cypher("CREATE (:Account {id: 1, name: 'c'})")
        .expect("the key is free after the table is dropped");
}

/// A lookup by key finds the row the key index names and still applies the
/// statement's other conditions, through inline filters and WHERE alike. A
/// value of another type than the key column answers as a scan would.
#[test]
fn a_key_lookup_answers_as_the_scan_would() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY, name STRING)")
        .expect("create");
    db.execute_cypher(
        "UNWIND range(1, 50) AS i CREATE (:Account {id: i, name: 'n' + toString(i)})",
    )
    .expect("insert");

    let count = |db: &mut Database, q: &str| db.execute_cypher(q).expect(q).len();
    assert_eq!(count(&mut db, "MATCH (a:Account {id: 7}) RETURN a"), 1);
    assert_eq!(
        count(&mut db, "MATCH (a:Account {id: 7, name: 'n7'}) RETURN a"),
        1
    );
    assert_eq!(
        count(&mut db, "MATCH (a:Account {id: 7, name: 'other'}) RETURN a"),
        0,
        "a non-key filter still applies"
    );
    assert_eq!(count(&mut db, "MATCH (a:Account {id: 51}) RETURN a"), 0);
    assert_eq!(
        count(&mut db, "MATCH (a:Account) WHERE a.id = 7 RETURN a"),
        1
    );
    assert_eq!(
        count(
            &mut db,
            "MATCH (a:Account) WHERE a.id = 7 AND a.name = 'other' RETURN a"
        ),
        0
    );
    assert_eq!(
        count(
            &mut db,
            "MATCH (a:Account) WHERE a.id = 7 OR a.id = 8 RETURN a"
        ),
        2,
        "a disjunction is not a key lookup"
    );
    let rows = db
        .execute_sql("SELECT name FROM Account WHERE id = 42")
        .expect("sql");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("name"), Some(&Value::String("n42".into())));

    for q in [
        "MATCH (a:Account) WHERE a.id = 7.0 RETURN a",
        "MATCH (a:Account {id: 7.0}) RETURN a",
    ] {
        let by_type = count(&mut db, q);
        let scanned = count(
            &mut db,
            &q.replace("MATCH (a:Account", "MATCH (a:Account) WITH a MATCH (a"),
        );
        assert_eq!(by_type, scanned, "{q}");
    }
}

/// A row's key is its identity and does not change, the way `_id` does not:
/// setting or removing a key column is refused.
#[test]
fn a_key_column_cannot_be_changed() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY, name STRING)")
        .expect("create");
    db.execute_cypher("CREATE (:Account {id: 1, name: 'a'})")
        .expect("insert");
    assert!(
        db.execute_cypher("MATCH (a:Account {id: 1}) SET a.id = 2")
            .is_err(),
        "a key column cannot be set"
    );
    assert!(
        db.execute_sql("UPDATE Account SET id = 2 WHERE id = 1")
            .is_err(),
        "nor through SQL"
    );
    assert!(
        db.execute_cypher("MATCH (a:Account {id: 1}) REMOVE a.id")
            .is_err(),
        "nor removed"
    );
    let rows = db
        .execute_cypher("MATCH (a:Account {id: 1}) RETURN a.name AS name")
        .expect("match");
    assert_eq!(rows.len(), 1, "the row keeps its key");
}

/// Key uniqueness holds across a reopen.
#[test]
fn an_existing_key_is_refused_after_a_reopen() {
    let dir = tempfile::tempdir().unwrap();
    {
        let mut db = Database::open(dir.path()).expect("open db");
        db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY)")
            .expect("create");
        db.execute_cypher("CREATE (:Account {id: 1})")
            .expect("insert");
    }
    let mut db = Database::open(dir.path()).expect("reopen db");
    let err = db
        .execute_cypher("CREATE (:Account {id: 1})")
        .expect_err("the key still exists");
    assert!(err.to_string().contains("already exists"), "{err}");
}

/// A columnar table enforces its key the same way.
#[test]
fn a_columnar_table_refuses_an_existing_key() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher("CREATE TABLE Trade (id BIGINT PRIMARY KEY, sym STRING) STORAGE COLUMNAR")
        .expect("create");
    db.execute_cypher("CREATE (:Trade {id: 1, sym: 'AAPL'})")
        .expect("insert");
    let err = db
        .execute_cypher("CREATE (:Trade {id: 1, sym: 'MSFT'})")
        .expect_err("the key exists");
    assert!(err.to_string().contains("already exists"), "{err}");
    let rows = db
        .execute_cypher("MATCH (t:Trade {id: 1}) RETURN t.sym AS sym")
        .expect("match");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("sym"), Some(&Value::String("AAPL".into())));
}

#[test]
fn create_table_rejects_unknown_column_type() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");

    // QUATERNION is not a supported column type.
    assert!(
        db.execute_cypher("CREATE TABLE Bad (id BIGINT PRIMARY KEY, q QUATERNION)")
            .is_err()
    );
    // The failed CREATE left no table behind.
    assert!(trees_of(dir.path(), "Bad").is_empty());
}

#[test]
fn drop_table_rejects_non_table_label() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");

    // A plain graph label is not a table.
    db.execute_cypher("CREATE (n:Person {name: 'Alice'})")
        .expect("create node");
    assert!(db.execute_cypher("DROP TABLE Person").is_err());
}

#[test]
fn columnar_table_survives_database_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let tree = {
        let mut db = Database::open(dir.path()).expect("open db");
        db.execute_cypher(
            "CREATE TABLE Trade (id BIGINT PRIMARY KEY, sym STRING NOT NULL) STORAGE COLUMNAR",
        )
        .expect("create");
        let tree = db.engine().table_tree_id("Trade").expect("the tree's id");
        assert!(db.engine().columnar_table_tree(&tree).is_some());
        tree
    };

    // Reopen the same directory: the columnar tree is recovered AND the schema
    // is still registered (a duplicate CREATE is rejected).
    let mut db = Database::open(dir.path()).expect("reopen db");
    assert!(
        db.engine().columnar_table_tree(&tree).is_some(),
        "columnar tree must survive reopen"
    );
    assert_eq!(trees_of(dir.path(), "Trade"), [tree], "and no other");
    assert!(
        db.execute_cypher("CREATE TABLE Trade (id BIGINT PRIMARY KEY) STORAGE COLUMNAR")
            .is_err(),
        "table schema must survive reopen (duplicate rejected)"
    );
}

#[test]
fn row_table_insert_and_match_by_primary_key() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY, name STRING)")
        .expect("create");
    db.execute_cypher("CREATE (a:Account {id: 1, name: 'Alice'})")
        .expect("insert");

    let rows = db
        .execute_cypher("MATCH (a:Account {id: 1}) RETURN a.name AS name")
        .expect("match");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("name"), Some(&Value::String("Alice".into())));
}

#[test]
fn row_table_data_survives_reopen() {
    let dir = tempfile::tempdir().unwrap();
    {
        let mut db = Database::open(dir.path()).expect("open db");
        db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY, name STRING)")
            .expect("create");
        db.execute_cypher("CREATE (a:Account {id: 1, name: 'Alice'})")
            .expect("insert");
    }
    let mut db = Database::open(dir.path()).expect("reopen db");
    let rows = db
        .execute_cypher("MATCH (a:Account {id: 1}) RETURN a.name AS name")
        .expect("match after reopen");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("name"), Some(&Value::String("Alice".into())));
}

#[test]
fn columnar_table_insert_and_match_by_primary_key() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher(
        "CREATE TABLE Trade (id BIGINT PRIMARY KEY, sym STRING NOT NULL) STORAGE COLUMNAR",
    )
    .expect("create");
    db.execute_cypher("CREATE (t:Trade {id: 1, sym: 'AAPL'})")
        .expect("insert 1");
    db.execute_cypher("CREATE (t:Trade {id: 2, sym: 'MSFT'})")
        .expect("insert 2");

    let rows = db
        .execute_cypher("MATCH (t:Trade {id: 1}) RETURN t.sym AS sym")
        .expect("match");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("sym"), Some(&Value::String("AAPL".into())));

    let all = db
        .execute_cypher("MATCH (t:Trade) RETURN t.sym AS sym")
        .expect("scan all");
    assert_eq!(all.len(), 2, "both columnar rows must be scanned");
}

#[test]
fn columnar_table_data_survives_reopen() {
    let dir = tempfile::tempdir().unwrap();
    {
        let mut db = Database::open(dir.path()).expect("open db");
        db.execute_cypher(
            "CREATE TABLE Trade (id BIGINT PRIMARY KEY, sym STRING) STORAGE COLUMNAR",
        )
        .expect("create");
        db.execute_cypher("CREATE (t:Trade {id: 1, sym: 'AAPL'})")
            .expect("insert");
    }
    let mut db = Database::open(dir.path()).expect("reopen db");
    let rows = db
        .execute_cypher("MATCH (t:Trade {id: 1}) RETURN t.sym AS sym")
        .expect("match after reopen");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("sym"), Some(&Value::String("AAPL".into())));
}

#[test]
fn dropped_table_stays_dropped_after_reopen() {
    let dir = tempfile::tempdir().unwrap();
    {
        let mut db = Database::open(dir.path()).expect("open db");
        db.execute_cypher("CREATE TABLE T (id BIGINT PRIMARY KEY) STORAGE COLUMNAR")
            .expect("create");
        db.execute_cypher("DROP TABLE T").expect("drop");
    }

    // After reopen the drop persists: the name is free to re-create.
    let mut db = Database::open(dir.path()).expect("reopen db");
    assert!(trees_of(dir.path(), "T").is_empty());
    db.execute_cypher("CREATE TABLE T (id BIGINT PRIMARY KEY) STORAGE COLUMNAR")
        .expect("recreate after reopen");
}

#[test]
fn sql_insert_and_select_on_row_table() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    // DDL via cypher; DML via SQL — both over the one engine + IR.
    db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY, name STRING)")
        .expect("create table");
    db.execute_sql("INSERT INTO Account (id, name) VALUES (1, 'Alice')")
        .expect("sql insert");
    db.execute_sql("INSERT INTO Account (id, name) VALUES (2, 'Bob')")
        .expect("sql insert 2");

    let rows = db
        .execute_sql("SELECT name FROM Account WHERE id = 1")
        .expect("sql select");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("name"), Some(&Value::String("Alice".into())));

    let all = db
        .execute_sql("SELECT id FROM Account")
        .expect("sql select all");
    assert_eq!(all.len(), 2);
}

#[test]
fn sql_select_reads_rows_written_by_cypher() {
    // SQL and Cypher are two dialects over one store: a Cypher-created row is
    // visible to a SQL SELECT on the same table.
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY, name STRING)")
        .expect("create");
    db.execute_cypher("CREATE (a:Account {id: 5, name: 'Carol'})")
        .expect("cypher insert");

    let rows = db
        .execute_sql("SELECT name FROM Account WHERE id = 5")
        .expect("sql select");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("name"), Some(&Value::String("Carol".into())));
}

#[test]
fn sql_update_modifies_matching_row() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY, name STRING)")
        .expect("create");
    db.execute_sql("INSERT INTO Account (id, name) VALUES (1, 'Alice')")
        .expect("insert");

    db.execute_sql("UPDATE Account SET name = 'Alicia' WHERE id = 1")
        .expect("update");

    let rows = db
        .execute_sql("SELECT name FROM Account WHERE id = 1")
        .expect("select");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("name"), Some(&Value::String("Alicia".into())));
}

#[test]
fn sql_delete_removes_matching_row() {
    let dir = tempfile::tempdir().unwrap();
    let mut db = Database::open(dir.path()).expect("open db");
    db.execute_cypher("CREATE TABLE Account (id BIGINT PRIMARY KEY, name STRING)")
        .expect("create");
    db.execute_sql("INSERT INTO Account (id, name) VALUES (1, 'Alice')")
        .expect("insert 1");
    db.execute_sql("INSERT INTO Account (id, name) VALUES (2, 'Bob')")
        .expect("insert 2");

    db.execute_sql("DELETE FROM Account WHERE id = 1")
        .expect("delete");

    let gone = db
        .execute_sql("SELECT name FROM Account WHERE id = 1")
        .expect("select gone");
    assert_eq!(gone.len(), 0, "deleted row must not be found");
    let remaining = db
        .execute_sql("SELECT id FROM Account")
        .expect("select all");
    assert_eq!(remaining.len(), 1, "the other row remains");
}
