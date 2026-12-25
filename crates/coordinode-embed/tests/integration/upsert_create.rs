//! What UPSERT creates when it finds no match: the whole pattern of its
//! ON CREATE, as a CREATE of the same patterns would.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;

fn open_db() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    (Database::open(dir.path()).expect("open"), dir)
}

fn count(db: &mut Database, query: &str) -> Value {
    let rows = db.execute_cypher(query).expect(query);
    rows[0].get("n").cloned().expect("a count")
}

/// The one relationship there is, read by itself: from the `A` to the `B`
/// with its property, and no node beside its two.
fn assert_one_path(db: &mut Database, after: &str) {
    let rows = db
        .execute_cypher("MATCH (a:A)-[r:R]->(b:B) RETURN a.k AS a, r.w AS w, b.k AS b")
        .expect("read");
    let read: Vec<_> = rows
        .iter()
        .map(|row| ["a", "w", "b"].map(|name| row.get(name).cloned()))
        .collect();
    let int = |n| Some(Value::Int(n));
    assert_eq!(read, [[int(1), int(5), int(2)]], "{after}");
    assert_eq!(
        count(db, "MATCH (n) RETURN count(n) AS n"),
        Value::Int(2),
        "{after}"
    );
    assert_eq!(
        count(db, "MATCH ()-[r]->() RETURN count(r) AS n"),
        Value::Int(1),
        "{after}"
    );
}

/// The relationship is created between the nodes made with it, whether its
/// ends have a name or not and from whichever end it is written, with its
/// property. The same UPSERT again finds that path and creates nothing.
#[test]
fn a_relationship_is_created_between_the_ends_of_its_pattern() {
    for upsert in [
        "UPSERT MATCH (:A {k: 1})-[:R {w: 5}]->(:B {k: 2}) \
         ON CREATE CREATE (:A {k: 1})-[:R {w: 5}]->(:B {k: 2})",
        "UPSERT MATCH (a:A {k: 1})-[:R {w: 5}]->(:B {k: 2}) \
         ON CREATE CREATE (a:A {k: 1})-[:R {w: 5}]->(:B {k: 2})",
        "UPSERT MATCH (:A {k: 1})-[r:R {w: 5}]->(b:B {k: 2}) \
         ON CREATE CREATE (:A {k: 1})-[r:R {w: 5}]->(b:B {k: 2})",
        "UPSERT MATCH (:B {k: 2})<-[:R {w: 5}]-(:A {k: 1}) \
         ON CREATE CREATE (:B {k: 2})<-[:R {w: 5}]-(:A {k: 1})",
        "UPSERT MATCH (b:B {k: 2})<-[:R {w: 5}]-(:A {k: 1}) \
         ON CREATE CREATE (b:B {k: 2})<-[:R {w: 5}]-(:A {k: 1})",
        "UPSERT MATCH (:A {k: 1})-[:R {w: 5}]->(:B {k: 2}) \
         ON CREATE CREATE (a:A {k: 1}), (a)-[:R {w: 5}]->(:B {k: 2})",
    ] {
        let (mut db, _dir) = open_db();
        db.execute_cypher(upsert).expect(upsert);
        assert_one_path(&mut db, upsert);
        db.execute_cypher(upsert).expect(upsert);
        assert_one_path(&mut db, &format!("again: {upsert}"));
    }
}

/// The trigger of the created relationship is told its properties.
#[test]
fn the_trigger_of_a_created_relationship_sees_its_properties() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(
        "CREATE TRIGGER told ON [:R] CREATE BEFORE COMMIT \
         EXECUTE CREATE (l:Told {after: $after})",
    )
    .expect("the trigger");
    db.execute_cypher(
        "UPSERT MATCH (:A {k: 1})-[:R {w: 5}]->(:B {k: 2}) \
         ON CREATE CREATE (:A {k: 1})-[:R {w: 5}]->(:B {k: 2})",
    )
    .expect("upsert");
    let told = db
        .execute_cypher("MATCH (l:Told) RETURN l.after.w AS w")
        .expect("read");
    assert_eq!(told.len(), 1, "it fired once");
    assert_eq!(told[0].get("w"), Some(&Value::Int(5)));
}

/// A relationship that cannot be created takes the nodes made before it with
/// it: none of the pattern is stored.
#[test]
fn a_refused_relationship_leaves_no_nodes() {
    for (schema, create, refusal) in [
        // The write of the relationship itself is refused, its ends made.
        (
            None,
            "(:A {k: 1})-[:R {__src__: 1}]->(:B {k: 2})",
            "__src__",
        ),
        // A name only the match gave stands for no node when it found none.
        (None, "(a)-[:R]->(:B {k: 2})", "end 'a' is not bound"),
        (
            Some("CREATE EDGE TYPE R TEMPORAL"),
            "(:A {k: 1})-[:R {valid_from: 100}]->(:B {k: 2})",
            "edge of temporal type 'R'",
        ),
        (
            Some("CREATE EDGE TYPE R WITH (d: STRING NOT NULL) DISCRIMINATED BY (d)"),
            "(:A {k: 1})-[:R {d: 'x'}]->(:B {k: 2})",
            "identifies its instances by 'd'",
        ),
    ] {
        let (mut db, _dir) = open_db();
        if let Some(schema) = schema {
            db.execute_cypher(schema).expect(schema);
        }
        let refused = db
            .execute_cypher(&format!(
                "UPSERT MATCH (a:A {{k: 1}}) ON CREATE CREATE {create}"
            ))
            .expect_err(create);
        assert!(
            refused.to_string().contains(refusal),
            "{create}: {refused:?}"
        );
        assert_eq!(
            count(&mut db, "MATCH (n) RETURN count(n) AS n"),
            Value::Int(0),
            "{create}"
        );
    }
}
