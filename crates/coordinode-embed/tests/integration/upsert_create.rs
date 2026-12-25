//! What UPSERT creates when it finds no match: the whole pattern of its
//! ON CREATE, as a CREATE of the same patterns would, for each row it runs
//! for.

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

/// The rows of `query`, each by its columns `names`, sorted.
fn read<const N: usize>(db: &mut Database, query: &str, names: [&str; N]) -> Vec<[Value; N]> {
    let rows = db.execute_cypher(query).expect(query);
    let mut read: Vec<_> = rows
        .iter()
        .map(|row| names.map(|name| row.get(name).cloned().unwrap_or(Value::Null)))
        .collect();
    read.sort_by_key(|row| format!("{row:?}"));
    read
}

/// Every `Item` as its key, what created it and how often it was matched.
fn items(db: &mut Database) -> Vec<[Value; 3]> {
    let all = "MATCH (i:Item) RETURN i.k AS k, i.by AS by, i.seen AS seen";
    read(db, all, ["k", "by", "seen"])
}

fn ints<const N: usize>(row: [i64; N]) -> [Value; N] {
    row.map(Value::Int)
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

/// No row to run for: nothing is looked for, matched or created.
/// Bug prevented: the UPSERT ran once whatever the rows before it were.
#[test]
fn an_upsert_after_no_rows_writes_nothing() {
    for source in [
        "MATCH (s:Source)",
        "UNWIND [] AS x",
        "MATCH (s:Item) WHERE s.k = 9",
    ] {
        let (mut db, _dir) = open_db();
        db.execute_cypher("CREATE (:Item {k: 1, by: 0, seen: 0})")
            .expect("an item");
        for key in [1, 2] {
            let upsert = format!(
                "{source} UPSERT MATCH (i:Item {{k: {key}}}) \
                 ON MATCH SET i.seen = i.seen + 1 \
                 ON CREATE CREATE (:Item {{k: {key}, by: 7, seen: 0}}) \
                 RETURN 1 AS one"
            );
            let returned = db.execute_cypher(&upsert).expect(&upsert);
            assert_eq!(returned.len(), 0, "{upsert}");
            assert_eq!(items(&mut db), [ints([1, 0, 0])], "{upsert}");
        }
    }
}

/// Each row looks for and creates by its own values, whether an index answers
/// for the key or not; a key met again in the statement is matched, the node
/// its first row created included, and an ON MATCH reads the row too.
#[test]
fn an_upsert_runs_for_each_row() {
    for index in [None, Some("CREATE INDEX item_k ON :Item(k)")] {
        let (mut db, _dir) = open_db();
        if let Some(index) = index {
            db.execute_cypher(index).expect(index);
        }
        db.execute_cypher("CREATE (:Item {k: 3, by: 0, seen: 0})")
            .expect("an item");
        let returned = read(
            &mut db,
            "UNWIND [{k: 1, by: 10}, {k: 2, by: 20}, {k: 1, by: 30}, {k: 3, by: 40}] AS row \
             UPSERT MATCH (i:Item {k: row.k}) \
             ON MATCH SET i.seen = i.seen + row.by \
             ON CREATE CREATE (i:Item {k: row.k, by: row.by, seen: 0}) \
             RETURN row.by AS row, i.k AS k, i.seen AS seen",
            ["row", "k", "seen"],
        );
        let expected = [[10, 1, 0], [20, 2, 0], [30, 1, 30], [40, 3, 40]];
        assert_eq!(returned, expected.map(ints), "{index:?}");
        assert_eq!(
            items(&mut db),
            [[1, 10, 30], [2, 20, 0], [3, 0, 40]].map(ints),
            "{index:?}"
        );
    }
}

/// The nodes a MATCH before it bound are those the pattern names and those
/// the relationship is created between: one of another node does not stand
/// for this one's, and the ON CREATE makes no second node of them.
#[test]
fn an_upsert_joins_the_nodes_its_row_binds() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (:U {k: 1})-[:R {n: 0}]->(:T {k: 9})")
        .expect("one that has it");
    db.execute_cypher("CREATE (:U {k: 2})")
        .expect("one without");
    let upsert = "MATCH (u:U) \
                  UPSERT MATCH (u)-[r:R]->(t:T) \
                  ON MATCH SET r.n = r.n + u.k \
                  ON CREATE CREATE (u)-[:R {n: 100}]->(:T {k: u.k})";
    let all = "MATCH (u:U)-[r:R]->(t:T) RETURN u.k AS u, r.n AS n, t.k AS t";
    for (time, expected) in [
        ("the first", [[1, 1, 9], [2, 100, 2]]),
        ("the second", [[1, 2, 9], [2, 102, 2]]),
    ] {
        db.execute_cypher(upsert).expect(upsert);
        assert_eq!(
            read(&mut db, all, ["u", "n", "t"]),
            expected.map(ints),
            "{time}"
        );
        assert_eq!(
            count(&mut db, "MATCH (n) RETURN count(n) AS n"),
            Value::Int(4),
            "{time}"
        );
    }
    // Between two bound nodes: the pair without one gets it, the other is
    // matched.
    db.execute_cypher(
        "MATCH (u:U), (t:T {k: 9}) \
         UPSERT MATCH (u)-[r:R]->(t) \
         ON MATCH SET r.n = 0 \
         ON CREATE CREATE (u)-[:R {n: 7}]->(t)",
    )
    .expect("between bound nodes");
    assert_eq!(
        read(&mut db, all, ["u", "n", "t"]),
        [[1, 0, 9], [2, 102, 2], [2, 7, 9]].map(ints)
    );
}

/// The elements of a FOREACH are the rows of the UPSERT in it.
#[test]
fn an_upsert_in_a_foreach_runs_for_each_element() {
    let (mut db, _dir) = open_db();
    db.execute_cypher(
        "FOREACH (x IN [1, 2, 1] | \
         UPSERT MATCH (i:Item {k: x}) \
         ON MATCH SET i.seen = i.seen + x \
         ON CREATE CREATE (:Item {k: x, by: x, seen: 0}))",
    )
    .expect("each element");
    assert_eq!(items(&mut db), [[1, 1, 1], [2, 2, 0]].map(ints));
    db.execute_cypher(
        "FOREACH (x IN [] | \
         UPSERT MATCH (i:Item {k: 5}) \
         ON CREATE CREATE (:Item {k: 5, by: 5, seen: 0}))",
    )
    .expect("no element");
    assert_eq!(items(&mut db), [[1, 1, 1], [2, 2, 0]].map(ints));
}

/// A row refused takes what the rows before it wrote with it, created and
/// matched alike, whichever branch refuses it.
#[test]
fn a_row_refused_leaves_nothing_of_the_rows_before_it() {
    for (rows, refused_in) in [
        (
            "[{k: 1, by: 10}, {k: 2, by: 20}, {k: 3, by: 'x'}]",
            "create",
        ),
        ("[{k: 1, by: 10}, {k: 2, by: 20}, {k: 1, by: 'x'}]", "match"),
    ] {
        let (mut db, _dir) = open_db();
        db.execute_cypher("CREATE NODE TYPE Item WITH (k: INT, by: INT, seen: INT)")
            .expect("the type");
        db.execute_cypher("CREATE (:Item {k: 1, by: 0, seen: 0})")
            .expect("an item");
        let refused = db
            .execute_cypher(&format!(
                "UNWIND {rows} AS row \
                 UPSERT MATCH (i:Item {{k: row.k}}) \
                 ON MATCH SET i.seen = row.by \
                 ON CREATE CREATE (:Item {{k: row.k, by: row.by, seen: 0}})"
            ))
            .expect_err(refused_in);
        assert!(
            matches!(
                &refused,
                coordinode_embed::DatabaseError::SchemaViolation(_)
            ),
            "{refused_in}: {refused:?}"
        );
        assert_eq!(items(&mut db), [ints([1, 0, 0])], "{refused_in}");
        assert_eq!(
            count(&mut db, "MATCH (n) RETURN count(n) AS n"),
            Value::Int(1),
            "{refused_in}"
        );
    }
}

/// Two transactions open side by side each run their UPSERT over an own row,
/// and commit one after the other. A pattern is of the node its row binds:
/// for different nodes both commit, for one node the second is refused, as
/// it is for a label or a relationship the node was given since.
#[test]
fn an_upsert_is_kept_apart_by_the_node_its_row_binds() {
    let joins = |k| {
        format!(
            "MATCH (u:U {{k: {k}}}) UPSERT MATCH (u)-[:R]->(:T {{k: 5}}) \
             ON CREATE CREATE (u)-[:R]->(:T {{k: 5}})"
        )
    };
    let marks = "MATCH (u:U {k: 1}) UPSERT MATCH (u:Vip) ON CREATE CREATE (:Log)";
    let labels = |k| format!("MATCH (u:U {{k: {k}}}) SET u:Vip");
    let links = |k| format!("MATCH (u:U {{k: {k}}}), (t:Known) CREATE (u)-[:R]->(t)");
    let to_known = "MATCH (u:U {k: 1}), (t:Known) UPSERT MATCH (u)-[:R]->(t) \
                    ON CREATE CREATE (:Log)";
    for (first, second, conflicts) in [
        (joins(1), joins(2), false),
        (joins(1), joins(1), true),
        (labels(2), marks.to_owned(), false),
        (labels(1), marks.to_owned(), true),
        (links(2), to_known.to_owned(), false),
        (links(1), to_known.to_owned(), true),
    ] {
        let (mut db, _dir) = open_db();
        db.execute_cypher("CREATE (:U {k: 1}), (:U {k: 2}), (:Known)")
            .expect("the nodes");
        let one = db.begin_transaction().expect("begin");
        let other = db.begin_transaction().expect("begin");
        // The second reads its view before the first commits.
        db.execute_in_transaction(one, &first, None).expect(&first);
        db.execute_in_transaction(other, &second, None)
            .expect(&second);
        db.commit_transaction(one).expect(&first);
        let committed = db.commit_transaction(other);
        assert_eq!(
            matches!(
                &committed,
                Err(coordinode_embed::DatabaseError::TransactionConflict { .. })
            ),
            conflicts,
            "{first} beside {second}: {committed:?}"
        );
        assert_eq!(committed.is_err(), conflicts, "{second}: {committed:?}");
        let made = "MATCH (n) WHERE n:T OR n:Log RETURN count(n) AS n";
        let firsts = i64::from(first.contains("ON CREATE"));
        assert_eq!(
            count(&mut db, made),
            Value::Int(firsts + i64::from(!conflicts)),
            "{first} beside {second}"
        );
    }
}
