//! Integration tests: `ALTER LABEL <type> SET history.layout` changes where
//! a temporal type's history lives, never what it answers.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;

/// One year in microseconds, the valid-time unit.
const YEAR: i64 = 365 * 24 * 3600 * 1_000_000;

fn now_us() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_micros() as i64
}

fn open_db() -> Database {
    let mut db = Database::open_in_memory().expect("open");
    db.execute_cypher(
        "CREATE NODE TYPE Emp TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("temporal label");
    db
}

/// The names the nodes hold at valid-time instant `t`, at system time `as_of`
/// when given, sorted.
fn held_at(db: &mut Database, t: i64, as_of: Option<u64>) -> Vec<String> {
    let as_of = as_of.map_or(String::new(), |s| format!(" AS OF TIMESTAMP {s}"));
    let mut out: Vec<String> = db
        .execute_cypher(&format!(
            "MATCH (n:Emp) WHERE temporal_active_at(n, {t}) RETURN n.name AS name{as_of}"
        ))
        .expect("query")
        .iter()
        .map(|r| match r.get("name") {
            Some(Value::String(s)) => s.clone(),
            other => panic!("name: {other:?}"),
        })
        .collect();
    out.sort();
    out
}

/// What `ALTER LABEL ... SET history.layout` answers: the layout and how many
/// assertions it moved.
fn alter(db: &mut Database, layout: &str) -> (String, i64) {
    let rows = db
        .execute_cypher(&format!("ALTER LABEL Emp SET history.layout = '{layout}'"))
        .expect("alter");
    let layout = match rows[0].get("history_layout") {
        Some(Value::String(s)) => s.clone(),
        other => panic!("history_layout: {other:?}"),
    };
    let moved = match rows[0].get("moved") {
        Some(Value::Int(n)) => *n,
        other => panic!("moved: {other:?}"),
    };
    (layout, moved)
}

/// A temporal type's history moves to each layout and back, every answer at
/// every valid instant and system time staying what it was: before the
/// change, after it, after writes made in the new layout and after moving
/// back. A move finds every assertion of the nodes written before it, and a
/// repeat of the statement moves nothing.
#[test]
fn a_history_layout_change_moves_storage_and_keeps_every_answer() {
    let mut db = open_db();
    let now = now_us();
    for (name, from, to) in [
        ("ada", now - 2 * YEAR, Some(now + YEAR)),
        ("bob", now - YEAR, None),
    ] {
        let to = to.map_or(String::new(), |t| format!(", valid_to: {t}"));
        db.execute_cypher(&format!(
            "CREATE (:Emp {{name: '{name}', valid_from: {from}{to}}})"
        ))
        .expect("create");
    }
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(
        tx,
        &format!(
            "MATCH (n:Emp {{name: 'ada'}}) SET n.valid_to = {}",
            now - YEAR / 2
        ),
        None,
    )
    .expect("correct");
    let corrected_at = db
        .commit_transaction(tx)
        .expect("commit")
        .commit_ts
        .as_raw();

    let instants = [now - 3 * YEAR / 2, now - 3 * YEAR / 4, now, now + 2 * YEAR];
    let answers = |db: &mut Database| -> Vec<Vec<String>> {
        let mut out = Vec::new();
        for t in instants {
            out.push(held_at(db, t, None));
            out.push(held_at(db, t, Some(corrected_at - 1)));
        }
        out
    };
    let before = answers(&mut db);

    let (layout, moved) = alter(&mut db, "time");
    assert_eq!(layout, "time");
    assert!(moved > 0, "the stored history moves");
    assert_eq!(
        answers(&mut db),
        before,
        "the same answers in the time layout"
    );
    assert_eq!(alter(&mut db, "TIME").1, 0, "a repeat moves nothing");

    // Written in the new layout, read with the rest.
    db.execute_cypher(&format!(
        "CREATE (:Emp {{name: 'cy', valid_from: {}}})",
        now - YEAR / 4
    ))
    .expect("create in the time layout");
    let mut with_cy = before.clone();
    for (i, t) in instants.iter().enumerate() {
        if *t >= now - YEAR / 4 {
            with_cy[2 * i].push("cy".to_string());
            with_cy[2 * i].sort();
        }
    }
    assert_eq!(answers(&mut db), with_cy);

    let (_, moved) = alter(&mut db, "both");
    assert!(moved > 0, "the time records move into blocks with an index");
    assert_eq!(
        answers(&mut db),
        with_cy,
        "the same answers in the both layout"
    );
    let (_, moved) = alter(&mut db, "entity");
    assert!(moved > 0, "the time index is dropped");
    assert_eq!(
        answers(&mut db),
        with_cy,
        "the same answers in the entity layout"
    );
}

/// A layout change survives a reopen: the type keeps its layout, the moved
/// history answers as before, a write after the reopen goes to the layout in
/// force, and the statement repeated after the reopen finds nothing to move.
#[test]
fn a_history_layout_survives_a_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");
    let now = now_us();
    let before;
    {
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher(
            "CREATE NODE TYPE Emp TEMPORAL WITH (name: STRING, valid_from: INT, valid_to: INT)",
        )
        .expect("temporal label");
        db.execute_cypher(&format!(
            "CREATE (:Emp {{name: 'ada', valid_from: {}}})",
            now - YEAR
        ))
        .expect("create");
        before = held_at(&mut db, now, None);
        let (_, moved) = alter(&mut db, "time");
        assert!(moved > 0);
    }
    let mut db = Database::open(dir.path()).expect("reopen");
    assert_eq!(
        held_at(&mut db, now, None),
        before,
        "the same answer after reopen"
    );
    db.execute_cypher(&format!(
        "CREATE (:Emp {{name: 'bob', valid_from: {}}})",
        now - YEAR / 2
    ))
    .expect("create after reopen");
    assert_eq!(held_at(&mut db, now, None), ["ada", "bob"]);
    assert_eq!(
        alter(&mut db, "time"),
        ("time".to_string(), 0),
        "the layout held through the reopen, and so did the move"
    );
}

/// Only a TEMPORAL node type has a history layout: a label without a
/// definition and a type that is not temporal are refused, and so is a
/// layout of no known name, with the catalog left as it was.
#[test]
fn a_history_layout_is_refused_where_no_history_is_laid_out() {
    let mut db = open_db();
    db.execute_cypher("CREATE NODE TYPE Plain WITH (name: STRING)")
        .expect("plain type");
    for statement in [
        "ALTER LABEL Nowhere SET history.layout = 'time'",
        "ALTER LABEL Plain SET history.layout = 'time'",
        "ALTER LABEL Emp SET history.layout = 'columns'",
    ] {
        assert!(db.execute_cypher(statement).is_err(), "{statement}");
    }
    assert_eq!(alter(&mut db, "entity"), ("entity".to_string(), 0));
}
