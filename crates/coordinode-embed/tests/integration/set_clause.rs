//! What one SET clause makes visible to its own items and to what follows it,
//! and what a row it skips leaves behind: nothing.

#![allow(clippy::expect_used, clippy::panic)]

use coordinode_core::graph::types::Value;
use coordinode_embed::{Database, DatabaseError};

fn run(db: &mut Database, statement: &str) -> Vec<Vec<Value>> {
    let rows = db
        .execute_cypher(statement)
        .unwrap_or_else(|e| panic!("{statement}: {e}"));
    let mut table: Vec<Vec<Value>> = rows
        .iter()
        .map(|row| row.values().cloned().collect())
        .collect();
    table.sort_by_key(|row| format!("{row:?}"));
    table
}

fn text(value: &str) -> Value {
    Value::String(value.into())
}

/// Two nodes of a STRICT type, `a` aged 1 and `b` aged 2, found by name
/// through an index. A committed change of one leaves an `Audit` node.
fn two_employees(temporal: &str) -> Database {
    let mut db = Database::open_in_memory().expect("open");
    let of_type = if temporal.is_empty() {
        "CREATE NODE TYPE Emp WITH (name: STRING, age: INT)"
    } else {
        "CREATE NODE TYPE Emp TEMPORAL WITH \
         (name: STRING, age: INT, valid_from: INT, valid_to: INT)"
    };
    for statement in [
        of_type,
        "ALTER LABEL Emp SET SCHEMA STRICT",
        "CREATE LABEL Extra AUXILIARY",
        "CREATE INDEX emp_name ON :Emp(name)",
        "CREATE TRIGGER changed ON :Emp UPDATE BEFORE COMMIT EXECUTE \
         CREATE (x:Audit {was: $before, now: $after})",
    ] {
        run(&mut db, statement);
    }
    run(
        &mut db,
        &format!("CREATE (:Emp {{name: 'a', age: 1{temporal}}})"),
    );
    run(
        &mut db,
        &format!("CREATE (:Emp {{name: 'b', age: 2{temporal}}})"),
    );
    db
}

const STORED: &str = "MATCH (n:Emp) RETURN n.age AS a, n.name AS b, labels(n) AS c";

fn stored(age: i64, name: &str) -> Vec<Value> {
    vec![Value::Int(age), text(name), Value::Array(vec![text("Emp")])]
}

/// ON VIOLATION SKIP leaves a node it skips as it was, also when an item
/// before the refused one was allowed: no property, no index entry, no
/// trigger fired. Bug prevented: the items before the refused one were
/// written, though the row was reported as skipped.
#[test]
fn a_skipped_node_keeps_everything_it_had() {
    for temporal in ["", ", valid_from: 1"] {
        let mut db = two_employees(temporal);
        let changed = run(
            &mut db,
            "MATCH (n:Emp) SET n.name = n.name + '!', \
             n.age = CASE WHEN n.name = 'b!' THEN 'old' ELSE 9 END \
             ON VIOLATION SKIP RETURN n.name AS a",
        );
        assert_eq!(changed, [[text("a!")]], "{temporal:?}");
        assert_eq!(
            run(&mut db, STORED),
            [stored(2, "b"), stored(9, "a!")],
            "{temporal:?}"
        );
        for (name, found) in [("b", 1), ("b!", 0), ("a", 0), ("a!", 1)] {
            let by_name = format!("MATCH (n:Emp) WHERE n.name = '{name}' RETURN n.age AS a");
            assert_eq!(run(&mut db, &by_name).len(), found, "{name} {temporal:?}");
        }
        // One event, of the node that was changed, open as it was.
        assert_eq!(audits(&mut db), [[Value::Int(1)]], "{temporal:?}");
        assert_eq!(
            run(&mut db, CHANGES),
            [[text("a"), text("a!"), Value::Null]],
            "{temporal:?}"
        );
    }
}

/// What the triggers of the employees were told.
const CHANGES: &str = "MATCH (x:Audit) \
     RETURN x.was.name AS a, x.now.name AS b, x.was.valid_to AS c";

/// Every change of a temporal node is told once, with the version it was and
/// the one it left: one that opens a version, one that ends the matched, and
/// a REMOVE. Bug prevented: none of them told a trigger.
#[test]
fn a_changed_version_tells_its_triggers() {
    for (change, told) in [
        (
            "SET n.name = 'z', n.age = 7",
            "x.now.name = 'z' AND x.now.age = 7 AND x.was.age = 1 \
             AND x.now.valid_from > x.was.valid_from AND x.now.valid_to IS NULL",
        ),
        (
            "SET n.valid_to = 5",
            "x.now.name = 'a' AND x.now.valid_to = 5 AND x.now.valid_from = 1",
        ),
        (
            "REMOVE n.age",
            "x.now.name = 'a' AND x.was.age = 1 AND x.now.age IS NULL \
             AND x.now.valid_from > x.was.valid_from",
        ),
    ] {
        let mut db = two_employees(", valid_from: 1");
        run(&mut db, &format!("MATCH (n:Emp {{name: 'a'}}) {change}"));
        assert_eq!(audits(&mut db), [[Value::Int(1)]], "{change}");
        let right = format!(
            "MATCH (x:Audit) WHERE x.was.name = 'a' AND x.was.valid_from = 1 \
             AND x.was.valid_to IS NULL AND {told} RETURN count(x) AS a"
        );
        assert_eq!(run(&mut db, &right), [[Value::Int(1)]], "{change}");
    }
}

/// Every form of an item before the refused one is left out with it, and so
/// is what the clause sets on another node of the same row.
#[test]
fn a_refused_item_leaves_out_every_other_of_its_row() {
    for items in [
        "n += {name: 'z'}, n.age = 'old'",
        "n = {name: 'z'}, n.age = 'old'",
        "n:Extra, n.age = 'old'",
        "n.age = 'old', n.name = 'z'",
        "m.name = 'z', n.age = 'old'",
        "n.name = 'z', n += {age: 'old'}",
        "n.name = 'z', n.unknown = 1",
        "n.name = 'z', n.unknown.inner = 1",
        "n.name = 'z', doc_push(n.unknown, 1)",
    ] {
        let mut db = two_employees("");
        let statement = format!(
            "MATCH (n:Emp {{name: 'a'}}), (m:Emp {{name: 'b'}}) \
             SET {items} ON VIOLATION SKIP RETURN n.name AS a"
        );
        assert!(run(&mut db, &statement).is_empty(), "{items}");
        assert_eq!(
            run(&mut db, STORED),
            [stored(1, "a"), stored(2, "b")],
            "{items}"
        );
        let fired = run(&mut db, "MATCH (x:Audit) RETURN count(x) AS a");
        assert_eq!(fired, [[Value::Int(0)]], "{items}");
        // Without SKIP the same items fail the statement.
        let failing = statement.replace(" ON VIOLATION SKIP", "");
        db.execute_cypher(&failing).expect_err(items);
        assert_eq!(
            run(&mut db, STORED),
            [stored(1, "a"), stored(2, "b")],
            "{items}"
        );
    }
}

/// ON VIOLATION SKIP does not reach a value another node holds: the statement
/// taking it fails whole, on its own and within a transaction, which it ends.
#[test]
fn a_unique_value_taken_is_not_skipped() {
    let mut db = two_employees("");
    run(&mut db, "CREATE UNIQUE INDEX emp_age ON :Emp(age)");
    let before = [stored(1, "a"), stored(2, "b")];
    let taking = "MATCH (n:Emp {name: 'b'}) SET n.name = 'z', n.age = 1 \
                  ON VIOLATION SKIP RETURN n.name AS a";
    let held = |refused: DatabaseError| match refused {
        DatabaseError::UniqueViolation { index, .. } => assert_eq!(index, "emp_age"),
        other => panic!("{other}"),
    };

    held(db.execute_cypher(taking).expect_err("the value is held"));
    assert_eq!(run(&mut db, STORED), before);

    let tx = db.begin_transaction().expect("begin");
    let refused = db.execute_in_transaction(tx, taking, None);
    held(refused.expect_err("the value is held"));
    db.commit_transaction(tx)
        .expect_err("the transaction ended");
    assert_eq!(run(&mut db, STORED), before);
}

/// The stored versions of the employees.
fn versions(db: &Database) -> usize {
    super::helpers::temporal_versions(db, "Emp").len()
}

/// Two names of one row that bind the same node change it together: every
/// item is kept, in written order, is seen by the ones after it under both
/// names, and one trigger is told of the whole change; of a temporal node one
/// version opens after it. Bugs prevented: each name made a version of its own
/// from the matched one, and the last written over the others; a change of any
/// other node was seen under the name it was made by alone.
#[test]
fn a_node_bound_by_two_names_is_changed_once() {
    const PAIR: &str = "MATCH (a:Emp {name: 'a'}), (b:Emp {name: 'a'})";
    for (change, name, age) in [
        ("a.name = 'z', b.age = 7", "z", Value::Int(7)),
        ("b.age = 7, a.name = 'z'", "z", Value::Int(7)),
        ("a.age = 3, b.age = 4", "a", Value::Int(4)),
        ("b.age = 4, a.age = 3", "a", Value::Int(3)),
        ("a = {name: 'z'}, b.age = 7", "z", Value::Int(7)),
        ("a.age = 7, b = {name: 'z'}", "z", Value::Null),
        ("a.name = 'z', b += {age: 7}", "z", Value::Int(7)),
        // An item sees what the ones before it set, by whatever name.
        ("a.age = 3, b.age = b.age + 1", "a", Value::Int(4)),
        ("a.age = 3, a.age = b.age + 1", "a", Value::Int(4)),
        ("a += {age: 3}, b.age = b.age + 1", "a", Value::Int(4)),
        (
            "a = {name: 'z'}, b.age = coalesce(b.age, 8)",
            "z",
            Value::Int(8),
        ),
        ("a:Extra, b.age = size(labels(b))", "a", Value::Int(2)),
        // So does what stands beside a subquery, which is itself given the
        // row as the clause found it.
        (
            "a.age = 3, b.age = b.age + COUNT { MATCH (x:Emp) }",
            "a",
            Value::Int(5),
        ),
        (
            "a.age = 3, b.age = COUNT { MATCH (x:Emp) WHERE x.age < b.age }",
            "a",
            Value::Int(0),
        ),
    ] {
        let ways = [
            ("", ""),
            ("", " ON VIOLATION SKIP"),
            (", valid_from: 1", ""),
            (", valid_from: 1", " ON VIOLATION SKIP"),
        ];
        for (temporal, skip) in ways {
            let mut db = two_employees(temporal);
            let same = format!("{PAIR} RETURN id(a) = id(b) AS a");
            assert_eq!(run(&mut db, &same), [[Value::Bool(true)]]);
            let query = format!(
                "{PAIR} SET {change}{skip} \
                 RETURN a.name AS a, a.age AS b, b.name AS c, b.age AS d"
            );
            let (name, age) = (text(name), age.clone());
            let shown = [name.clone(), age.clone(), name.clone(), age.clone()];
            assert_eq!(run(&mut db, &query), [shown], "{query} {temporal:?}");
            if !temporal.is_empty() {
                assert_eq!(versions(&db), 3, "{query}");
            }
            assert_eq!(audits(&mut db), [[Value::Int(1)]], "{query}");
            let told = "MATCH (x:Audit) RETURN x.was.name AS a, x.was.age AS b, \
                        x.now.name AS c, x.now.age AS d";
            let expected = [text("a"), Value::Int(1), name.clone(), age.clone()];
            assert_eq!(run(&mut db, told), [expected], "{query}");
            let current = "MATCH (n:Emp) WHERE n.name <> 'b' RETURN n.name AS a, n.age AS b";
            assert_eq!(run(&mut db, current), [[name, age]], "{query}");
        }
    }

    // Two nodes have a version and an event each.
    let mut db = two_employees(", valid_from: 1");
    run(
        &mut db,
        "MATCH (a:Emp {name: 'a'}), (b:Emp {name: 'b'}) SET a.name = 'z', b.age = 7",
    );
    assert_eq!(versions(&db), 4);
    assert_eq!(audits(&mut db), [[Value::Int(2)]]);
    assert_eq!(run(&mut db, STORED), [stored(1, "z"), stored(7, "b")]);
}

/// A row of ON VIOLATION SKIP refused under one name of a node is left out with
/// what the other name of it was given before.
#[test]
fn a_refusal_under_one_name_leaves_out_what_the_other_was_given() {
    for temporal in ["", ", valid_from: 1"] {
        let mut db = two_employees(temporal);
        let query = "MATCH (a:Emp {name: 'a'}), (b:Emp {name: 'a'}) \
                     SET a.age = 3, b.name = b.age ON VIOLATION SKIP RETURN a.age AS a";
        assert!(run(&mut db, query).is_empty(), "{temporal:?}");
        let unchanged = [stored(1, "a"), stored(2, "b")];
        assert_eq!(run(&mut db, STORED), unchanged, "{temporal:?}");
        assert_eq!(audits(&mut db), [[Value::Int(0)]], "{temporal:?}");
    }
}

/// The names of a node are the ones that bind it: another node, an unbound
/// name and a number equal to its id are left as they are, wherever the names
/// come from.
#[test]
fn only_the_names_of_a_node_show_its_change() {
    for names in [
        "MATCH (a:Emp {name: 'a'}), (c:Emp {name: 'b'}) \
         OPTIONAL MATCH (d:Emp {name: 'none'}) WITH a, a AS b, c, d, id(a) AS i SET",
        "MATCH (a:Emp {name: 'a'}), (b:Emp {name: 'a'}), (c:Emp {name: 'b'}) \
         OPTIONAL MATCH (d:Emp {name: 'none'}) WITH a, b, c, d, id(a) AS i \
         MERGE (a)-[:SAME]->(b) ON CREATE SET",
    ] {
        for temporal in ["", ", valid_from: 1"] {
            let mut db = two_employees(temporal);
            let query = format!(
                "{names} a.age = 3, b.age = b.age + c.age \
                 RETURN a.age AS a, b.age AS b, c.age AS c, d.age AS d, \
                 i = id(a) AND i = id(b) AS e"
            );
            let shown = [
                Value::Int(5),
                Value::Int(5),
                Value::Int(2),
                Value::Null,
                Value::Bool(true),
            ];
            assert_eq!(run(&mut db, &query), [shown], "{query} {temporal:?}");
            let kept = [stored(2, "b"), stored(5, "a")];
            assert_eq!(run(&mut db, STORED), kept, "{query} {temporal:?}");
        }
    }
}

/// A part of a document set through one name of a node is there under the
/// other, for the items after it and in the row returned, whichever of the
/// names comes first. Bug prevented: a version showed it twice under the name
/// it was set by and never under the first.
#[test]
fn a_part_of_a_document_is_shown_under_both_names() {
    for temporal in ["", ", valid_from: 1"] {
        for (set, read) in [("a", "b"), ("b", "a")] {
            let mut db = Database::open_in_memory().expect("open");
            let of_type = if temporal.is_empty() {
                "CREATE NODE TYPE Page WITH (title: STRING, body: DOCUMENT)"
            } else {
                "CREATE NODE TYPE Page TEMPORAL WITH \
                 (title: STRING, body: DOCUMENT, valid_from: INT, valid_to: INT)"
            };
            run(&mut db, of_type);
            let page = format!("CREATE (:Page {{title: 't', body: {{host: 'old'}}{temporal}}})");
            run(&mut db, &page);
            let query = format!(
                "MATCH (a:Page), (b:Page) SET {set}.body.host = 'new', a.title = {read}.body.host \
                 RETURN a.body.host AS a, b.body.host AS b, a.title AS c, b.title AS d"
            );
            let shown = ["new"; 4].map(text);
            assert_eq!(run(&mut db, &query), [shown], "{query} {temporal:?}");
            let kept = "MATCH (n:Page) RETURN n.body.host AS a, n.title AS b";
            assert_eq!(
                run(&mut db, kept),
                [["new"; 2].map(text)],
                "{query} {temporal:?}"
            );
        }
    }
}

/// A label given or taken through one name of a node, and the type it is
/// given, are the other's as well.
#[test]
fn the_labels_of_a_node_are_shown_under_both_names() {
    const PAIR: &str = "MATCH (a:Emp {name: 'a'}), (b:Emp {name: 'a'})";
    let mut db = two_employees("");
    run(
        &mut db,
        "CREATE NODE TYPE Boss WITH (name: STRING, age: INT)",
    );
    for (change, expected) in [
        ("SET a:Extra", vec!["Emp", "Extra"]),
        ("REMOVE a:Extra", vec!["Emp"]),
        ("RETYPE NODE a TO Boss SET a.age = 5", vec!["Boss"]),
    ] {
        let query = format!("{PAIR} {change} RETURN labels(a) AS a, labels(b) AS b");
        let expected = labels(&expected);
        assert_eq!(
            run(&mut db, &query),
            [[expected.clone(), expected]],
            "{query}"
        );
    }
}

/// The same for REMOVE: what every name removes is gone from the node, and
/// from the row under each of them; of a temporal one a single version opens.
#[test]
fn a_node_bound_by_two_names_loses_what_each_removes() {
    for temporal in ["", ", valid_from: 1"] {
        let mut db = two_employees(temporal);
        let gone = run(
            &mut db,
            "MATCH (a:Emp {name: 'a'}), (b:Emp {name: 'a'}) REMOVE a.name, b.age \
             RETURN a.name AS a, a.age AS b, b.name AS c, b.age AS d, \
             coalesce(a.valid_from = b.valid_from, true) AS e, \
             coalesce(a.valid_from > 1, true) AS f",
        );
        let (null, yes) = (Value::Null, Value::Bool(true));
        let expected = [&null, &null, &null, &null, &yes, &yes].map(Value::clone);
        assert_eq!(gone, [expected], "{temporal:?}");
        if !temporal.is_empty() {
            assert_eq!(versions(&db), 3);
        }
        assert_eq!(audits(&mut db), [[Value::Int(1)]], "{temporal:?}");
        let whole = "MATCH (x:Audit) WHERE x.was.name = 'a' AND x.was.age = 1 \
                     AND x.now.name IS NULL AND x.now.age IS NULL RETURN count(x) AS a";
        assert_eq!(run(&mut db, whole), [[Value::Int(1)]], "{temporal:?}");
        let bare = "MATCH (n:Emp) WHERE n.name IS NULL AND n.age IS NULL RETURN count(n) AS a";
        assert_eq!(run(&mut db, bare), [[Value::Int(1)]], "{temporal:?}");
    }
}

/// A version matched by several rows, or by several runs of a FOREACH body,
/// is followed by one with the change of each: every change starts from what
/// the ones before it left and is told to the triggers so. The version matched
/// keeps its own properties and only ends. Bug prevented: every row started
/// from the matched version again, and the last written over the others.
#[test]
fn a_version_matched_by_several_rows_keeps_the_change_of_each() {
    let was = |name: &str, age: i64| [text(name), Value::Int(age)];
    for (first, second, between) in [
        ("{name: 'z'}", "{age: 7}", was("z", 1)),
        ("{age: 7}", "{name: 'z'}", was("a", 7)),
    ] {
        for change in [
            format!("UNWIND [{first}, {second}] AS patch SET n += patch"),
            format!("UNWIND [{first}, {second}] AS patch SET n += patch ON VIOLATION SKIP"),
            format!("FOREACH (patch IN [{first}, {second}] | SET n += patch)"),
        ] {
            let mut db = two_employees(", valid_from: 1");
            run(&mut db, &format!("MATCH (n:Emp {{name: 'a'}}) {change}"));
            let kept = [stored(2, "b"), stored(7, "z")];
            assert_eq!(run(&mut db, STORED), kept, "{change}");
            for (name, found) in [("a", 0), ("z", 1), ("b", 1)] {
                let by_name = format!("MATCH (n:Emp {{name: '{name}'}}) RETURN n.age AS a");
                assert_eq!(run(&mut db, &by_name).len(), found, "{name}: {change}");
            }

            let stored = super::helpers::temporal_versions(&db, "Emp");
            assert_eq!(stored.len(), 3, "{change}: {stored:?}");
            let of_z =
                |v: &&std::collections::BTreeMap<String, Value>| v.get("name") == Some(&text("z"));
            let next = stored.iter().find(of_z).expect("the version opened");
            assert_eq!(next.get("age"), Some(&Value::Int(7)), "{change}");
            assert_eq!(next.get("valid_to"), None, "{change}");
            let first_of_it = stored
                .iter()
                .find(|v| v.get("id") == next.get("id") && !of_z(v))
                .expect("the version matched");
            assert_eq!(first_of_it.get("name"), Some(&text("a")), "{change}");
            assert_eq!(first_of_it.get("age"), Some(&Value::Int(1)), "{change}");
            assert_eq!(first_of_it.get("valid_from"), Some(&Value::Int(1)));
            let (ended, opened) = (first_of_it.get("valid_to"), next.get("valid_from"));
            assert_eq!(ended, opened, "{change}");

            let told = "MATCH (x:Audit) RETURN x.was.name AS a, x.was.age AS b, \
                        x.now.name AS c, x.now.age AS d";
            let [name, age] = between.clone();
            let (old_name, old_age) = (text("a"), Value::Int(1));
            let mut events = vec![
                vec![old_name, old_age, name.clone(), age.clone()],
                vec![name, age, text("z"), Value::Int(7)],
            ];
            events.sort_by_key(|event| format!("{event:?}"));
            assert_eq!(run(&mut db, told), events, "{change}");
        }
    }
}

/// The rows of one version return what each left it, labels and removals
/// included.
#[test]
fn the_rows_of_one_version_return_it_as_each_left_it() {
    let mut db = two_employees(", valid_from: 1");
    let returned = run(
        &mut db,
        "MATCH (n:Emp {name: 'a'}) UNWIND [{name: 'y'}, {age: 7}] AS patch \
         SET n += patch, n:Extra RETURN n.age AS a, n.name AS b, labels(n) AS c",
    );
    let both = labels(&["Emp", "Extra"]);
    let expected = [
        vec![Value::Int(1), text("y"), both.clone()],
        vec![Value::Int(7), text("y"), both.clone()],
    ];
    assert_eq!(returned, expected);
    assert_eq!(versions(&db), 3);
    let extra = "MATCH (n:Extra) RETURN n.name AS a, n.age AS b";
    assert_eq!(run(&mut db, extra), [[text("y"), Value::Int(7)]]);

    let removed = run(
        &mut db,
        "MATCH (n:Emp {name: 'y'}) UNWIND [1, 2] AS i REMOVE n.age, n:Extra \
         RETURN n.name AS a, n.age AS b, labels(n) AS c",
    );
    let bare = vec![text("y"), Value::Null, labels(&["Emp"])];
    assert_eq!(removed, [bare.clone(), bare]);
    assert_eq!(versions(&db), 4);
    assert!(run(&mut db, extra).is_empty());
}

/// Ending a version and changing its state are refused in one clause under
/// two names as under one, before anything is written; on two nodes both are
/// done.
#[test]
fn a_version_is_not_ended_by_one_name_and_changed_by_another() {
    const END: i64 = 4_000_000_000_000_000;
    let set = |b: &str, change: &str| {
        format!("MATCH (a:Emp {{name: 'a'}}), (b:Emp {{name: '{b}'}}) SET {change}")
    };
    for change in [
        format!("a.valid_to = {END}, b.age = 7"),
        format!("b.age = 7, a.valid_to = {END}"),
    ] {
        let mut db = two_employees(", valid_from: 1");
        let refused = db.execute_cypher(&set("a", &change)).expect_err(&change);
        let refused = refused.to_string();
        assert!(refused.contains("SET clause mixes"), "{change}: {refused}");
        assert_eq!(versions(&db), 2, "{change}");
        assert_eq!(audits(&mut db), [[Value::Int(0)]], "{change}");
        assert_eq!(run(&mut db, STORED), [stored(1, "a"), stored(2, "b")]);

        run(&mut db, &set("b", &change));
        assert_eq!(versions(&db), 3, "{change}");
        assert_eq!(audits(&mut db), [[Value::Int(2)]], "{change}");
        let ends = "MATCH (n:Emp) RETURN n.name AS a, n.valid_to AS b, n.age AS c";
        let expected = [
            [text("a"), Value::Int(END), Value::Int(1)],
            [text("b"), Value::Null, Value::Int(7)],
        ];
        assert_eq!(run(&mut db, ends), expected, "{change}");
    }

    // The end is seen under the other name by an item after it.
    for skip in ["", " ON VIOLATION SKIP"] {
        let mut db = two_employees(", valid_from: 1");
        let query = format!(
            "MATCH (a:Emp {{name: 'a'}}), (b:Emp {{name: 'a'}}), (c:Emp {{name: 'b'}}) \
             SET a.valid_to = {END}, c.age = b.valid_to{skip} \
             RETURN a.valid_to AS a, b.valid_to AS b, c.age AS c"
        );
        assert_eq!(run(&mut db, &query), [[END; 3].map(Value::Int)], "{query}");
    }
}

fn labels(names: &[&str]) -> Value {
    Value::Array(names.iter().copied().map(text).collect())
}

/// The audits an update of an employee left.
fn audits(db: &mut Database) -> Vec<Vec<Value>> {
    run(db, "MATCH (x:Audit) RETURN count(x) AS a")
}

/// A label an item adds is there for the items after it and in what the
/// clause hands on, as it is stored: once, beside those the node carries.
/// Bug prevented: the items after it were given the labels from before.
#[test]
fn a_label_is_seen_by_the_items_after_it() {
    for temporal in ["", ", valid_from: 1"] {
        for (items, age, all) in [
            ("n:Extra, n.age = size(labels(n))", 2, &["Emp", "Extra"][..]),
            // Before the label is added, and one it has.
            ("n.age = size(labels(n)), n:Extra", 1, &["Emp", "Extra"]),
            ("n:Emp, n.age = size(labels(n))", 1, &["Emp"]),
            (
                "n:Extra, n:Extra, n.age = size(labels(n))",
                2,
                &["Emp", "Extra"],
            ),
            (
                "n:Later, n:Extra, n.age = size(labels(n))",
                3,
                &["Emp", "Extra", "Later"],
            ),
        ] {
            for skip in ["", " ON VIOLATION SKIP"] {
                let mut db = two_employees(temporal);
                run(&mut db, "CREATE LABEL Later AUXILIARY");
                let seen = run(
                    &mut db,
                    &format!(
                        "MATCH (n:Emp {{name: 'a'}}) SET {items}{skip} \
                         RETURN n.age AS a, labels(n) AS b"
                    ),
                );
                let case = format!("{items}{skip} {temporal:?}");
                assert_eq!(seen, [[Value::Int(age), labels(all)]], "{case}");
                let read = "MATCH (n:Emp {name: 'a'}) RETURN n.age AS a, labels(n) AS b";
                assert_eq!(run(&mut db, read), seen, "{case}");
            }
        }
    }
}

/// A value refused for the label an item before it added leaves the row out
/// whole: no label, no property, no trigger. Without SKIP it fails the
/// statement. Bug prevented: the value was judged by the labels from before,
/// and the value the type refuses was stored.
#[test]
fn a_value_refused_for_an_added_label_leaves_out_the_row() {
    for temporal in ["", ", valid_from: 1"] {
        let mut db = two_employees(temporal);
        let statement = "MATCH (n:Emp {name: 'a'}) SET n:Extra, \
             n.age = CASE WHEN 'Extra' IN labels(n) THEN 'old' ELSE 9 END \
             ON VIOLATION SKIP RETURN n.age AS a";
        let before = [stored(1, "a"), stored(2, "b")];
        assert!(run(&mut db, statement).is_empty(), "{temporal:?}");
        assert_eq!(run(&mut db, STORED), before, "{temporal:?}");
        assert!(run(&mut db, "MATCH (n:Extra) RETURN n.age AS a").is_empty());
        assert_eq!(audits(&mut db), [[Value::Int(0)]], "{temporal:?}");

        let failing = statement.replace(" ON VIOLATION SKIP", "");
        db.execute_cypher(&failing).expect_err("a refused value");
        assert_eq!(run(&mut db, STORED), before, "{temporal:?}");
        assert_eq!(audits(&mut db), [[Value::Int(0)]], "{temporal:?}");
    }
}

/// The labels the type of a node implies are counted once beside those an
/// item adds, whether it adds another label or one of them.
#[test]
fn an_added_label_joins_those_the_type_implies() {
    for (added, age, all) in [
        ("n:Extra", 3, &["Boss", "Extra", "Staff"][..]),
        ("n:Staff", 2, &["Boss", "Staff"]),
    ] {
        for skip in ["", " ON VIOLATION SKIP"] {
            let mut db = Database::open_in_memory().expect("open");
            for statement in [
                "CREATE NODE TYPE Staff WITH (age: INT)",
                "CREATE NODE TYPE Boss IMPLIES (Staff) WITH (age: INT)",
                "CREATE LABEL Extra AUXILIARY",
                "CREATE (:Boss {age: 7})",
            ] {
                run(&mut db, statement);
            }
            let seen = run(
                &mut db,
                &format!(
                    "MATCH (n:Boss) SET {added}, n.age = size(labels(n)){skip} \
                     RETURN n.age AS a, labels(n) AS b"
                ),
            );
            assert_eq!(seen, [[Value::Int(age), labels(all)]], "{added}{skip}");
            let read = "MATCH (n:Staff) RETURN n.age AS a, labels(n) AS b";
            assert_eq!(run(&mut db, read), seen, "{added}{skip}");
        }
    }
}

/// A subquery after a label item sees the graph and the node from before the
/// clause, while the item's own expression sees the label.
#[test]
fn a_subquery_does_not_see_a_label_the_clause_adds() {
    let mut db = two_employees("");
    let seen = run(
        &mut db,
        "MATCH (n:Emp {name: 'a'}) SET n:Extra, \
         n.age = 10 * size(labels(n)) + COUNT { MATCH (x:Extra) } \
               + COUNT { MATCH (x:Emp) WHERE size(labels(n)) = 2 } \
         RETURN n.age AS a",
    );
    assert_eq!(seen, [[Value::Int(20)]]);
    let after = run(&mut db, "MATCH (x:Extra) RETURN count(x) AS a");
    assert_eq!(after, [[Value::Int(1)]]);
}

/// The triggers an update fires are those of the labels the node had before
/// the clause: one of a label the clause adds waits for the next update.
#[test]
fn a_label_fires_its_triggers_from_the_next_update_on() {
    let mut db = two_employees("");
    run(
        &mut db,
        "CREATE TRIGGER more ON :Extra UPDATE BEFORE COMMIT EXECUTE CREATE (x:More)",
    );
    let more = "MATCH (x:More) RETURN count(x) AS a";
    run(&mut db, "MATCH (n:Emp {name: 'a'}) SET n:Extra, n.age = 5");
    assert_eq!(audits(&mut db), [[Value::Int(1)]]);
    assert_eq!(run(&mut db, more), [[Value::Int(0)]]);
    run(&mut db, "MATCH (n:Emp {name: 'a'}) SET n.age = 6");
    assert_eq!(audits(&mut db), [[Value::Int(2)]]);
    assert_eq!(run(&mut db, more), [[Value::Int(1)]]);
}

/// An item sees what the ones before it set; a subquery of the clause sees
/// the row and the graph the clause was given, whether it names the node in
/// a pattern of its own or only reads it. The next clause sees both changed.
#[test]
fn a_subquery_in_a_set_reads_what_the_clause_was_given() {
    for inner in ["(x:Item)", "(s), (x:Item)"] {
        let mut db = Database::open_in_memory().expect("open");
        run(
            &mut db,
            "CREATE (:Sum {tens: 1}), (:Item {i: 1}), (:Item {i: 2})",
        );
        let count = format!("COUNT {{ MATCH {inner} WHERE x.i <= s.tens }}");
        let seen = run(
            &mut db,
            &format!(
                "MATCH (s:Sum) SET s.tens = 10, s.outside = s.tens, s.inside = {count} \
                 WITH s RETURN s.outside AS a, s.inside AS b, {count} AS c"
            ),
        );
        assert_eq!(seen, [[10, 1, 2].map(Value::Int)], "{inner}");
    }
}

/// A node a transaction changed a little and then writes whole has each of
/// its changes once, for the transaction and after its commit.
#[test]
fn a_node_written_whole_keeps_its_earlier_changes_once() {
    let mut db = Database::open_in_memory().expect("open");
    let filler = "x".repeat(4096);
    run(
        &mut db,
        &format!("CREATE (:Doc {{filler: '{filler}', n: 1, doc: {{tags: ['a'], hits: 1}}}})"),
    );
    let tx = db.begin_transaction().expect("begin");
    let large = "y".repeat(8192);
    for change in [
        "MATCH (d:Doc) SET doc_push(d.doc.tags, 'b')".to_owned(),
        "MATCH (d:Doc) SET doc_inc(d.doc.hits, 1), d.n = 2".to_owned(),
        // Too large a part of the node to be stored as a change of it.
        format!("MATCH (d:Doc) SET d.large = '{large}', doc_push(d.doc.tags, 'c')"),
    ] {
        db.execute_in_transaction(tx, &change, None)
            .unwrap_or_else(|e| panic!("{e}"));
    }
    let read =
        "MATCH (d:Doc) RETURN d.doc.tags AS a, d.doc.hits AS b, d.n AS c, size(d.large) AS e";
    let tags = ["a", "b", "c"].map(rmpv::Value::from).to_vec();
    let expected = vec![vec![
        Value::Document(rmpv::Value::Array(tags)),
        Value::Int(2),
        Value::Int(2),
        Value::Int(8192),
    ]];
    let own = db.execute_in_transaction(tx, read, None).expect(read);
    let own: Vec<Vec<Value>> = own
        .iter()
        .map(|row| row.values().cloned().collect())
        .collect();
    assert_eq!(own, expected);
    db.commit_transaction(tx).expect("commit");
    assert_eq!(run(&mut db, read), expected);
}

/// A property stored by its name, since its type does not declare it, is
/// there for ATTACH even when another type made the name a field: it is not
/// overwritten unasked.
#[test]
fn attach_finds_a_property_stored_by_its_name() {
    let mut db = Database::open_in_memory().expect("open");
    for statement in [
        "CREATE NODE TYPE Person WITH (name: STRING)",
        "ALTER LABEL Person SET SCHEMA VALIDATED",
        "CREATE (:Person {name: 'Ann', address: 'old'})",
        "CREATE NODE TYPE Shop WITH (address: STRING)",
        "CREATE (:Address {city: 'new'})",
        "MATCH (p:Person), (a:Address) CREATE (a)-[:HAS_ADDRESS]->(p)",
    ] {
        run(&mut db, statement);
    }
    let refused = db
        .execute_cypher("ATTACH (a:Address)-[:HAS_ADDRESS]->(p:Person) INTO p.address")
        .expect_err("the property is there");
    assert!(refused.to_string().contains("already exists"), "{refused}");
    assert_eq!(
        run(&mut db, "MATCH (p:Person) RETURN p.address AS a"),
        [[text("old")]]
    );
    assert_eq!(
        run(&mut db, "MATCH (a:Address) RETURN a.city AS a"),
        [[text("new")]]
    );
}

/// The stored versions of the nodes a statement started from by the name 'a',
/// in the order of their starts: name, age, start, end and whether it is a
/// tombstone.
fn history_of_a(db: &Database) -> Vec<[Option<Value>; 5]> {
    let stored = super::helpers::temporal_versions(db, "Emp");
    let first = stored
        .iter()
        .find(|v| v.get("name") == Some(&text("a")))
        .expect("the version matched");
    stored
        .iter()
        .filter(|v| v.get("id") == first.get("id"))
        .map(|v| {
            ["name", "age", "valid_from", "valid_to", "__deleted__"].map(|p| v.get(p).cloned())
        })
        .collect()
}

/// What a clause changes of a temporal node deleted before it in the statement
/// is changed nowhere: the node stays deleted, its history ends in the
/// tombstone, no index finds it, no UPDATE trigger is told, and the row keeps
/// the values it matched. Bug prevented: the clause opened a version where the
/// tombstone was, which brought the node back.
#[test]
fn a_deleted_version_is_not_opened_again() {
    const END: i64 = 4_000_000_000_000_000;
    for change in [
        "SET n.name = 'ghost'",
        "SET n.name = 'ghost' ON VIOLATION SKIP",
        "SET n.name = 'ghost', n.age = 8 ON VIOLATION SKIP",
        "SET n += {name: 'ghost'}",
        "SET n = {name: 'ghost'}",
        "SET n:Extra",
        "SET n.valid_to = 4000000000000001",
        "REMOVE n.age",
        "FOREACH (i IN [1] | SET n.name = 'ghost')",
    ] {
        for end in [None, Some(END)] {
            let end_given = end.map_or(String::new(), |end| format!(", valid_to: {end}"));
            let mut db = two_employees(&format!(", valid_from: 1{end_given}"));
            let query = format!(
                "MATCH (n:Emp {{name: 'a'}}) DELETE n {change} RETURN n.name AS a, labels(n) AS b"
            );
            let kept = vec![text("a"), labels(&["Emp"])];
            assert_eq!(run(&mut db, &query), [kept], "{query}");

            assert_eq!(run(&mut db, STORED), [stored(2, "b")], "{query}");
            for name in ["a", "ghost"] {
                let by_name = format!("MATCH (n:Emp {{name: '{name}'}}) RETURN n.age AS a");
                assert!(run(&mut db, &by_name).is_empty(), "{name}: {query}");
            }
            assert!(
                run(&mut db, "MATCH (n:Extra) RETURN n.name AS a").is_empty(),
                "{query}"
            );
            assert_eq!(audits(&mut db), [[Value::Int(0)]], "{query}");

            let history = history_of_a(&db);
            let [matched, tombstone] = history.as_slice() else {
                panic!("{query}: {history:?}");
            };
            let [name, age, start, ended, deleted] = matched;
            assert_eq!(name, &Some(text("a")), "{query}");
            assert_eq!(age, &Some(Value::Int(1)), "{query}");
            assert_eq!(start, &Some(Value::Int(1)), "{query}");
            assert_eq!(deleted, &None, "{query}");
            let [name, age, start, open, deleted] = tombstone;
            assert_eq!([name, age, open], [&None; 3], "{query}");
            assert_eq!(deleted, &Some(Value::Bool(true)), "{query}");
            // An open version ends where the tombstone starts, one with an end
            // keeps it.
            match end {
                None => assert_eq!(ended, start, "{query}"),
                Some(end) => assert_eq!(ended, &Some(Value::Int(end)), "{query}"),
            }
        }
    }
}

/// What a clause sets of a node deleted before it in the statement happens
/// nowhere, so the items after it read what the row matched, whether they are
/// judged before the row is written, evaluated ahead for a subquery, or
/// neither. Bug prevented: with ON VIOLATION SKIP, or ahead of a subquery, the
/// next item read the value the deleted node never got, and stored it.
#[test]
fn an_item_reads_nothing_set_of_a_deleted_node() {
    const SUBQUERY: &str = "COUNT { MATCH (x:Emp {name: 'b'}) }";
    for temporal in ["", ", valid_from: 1"] {
        for skip in ["", " ON VIOLATION SKIP"] {
            for sets in [
                "n.age = 99, m.age = n.age + 10".to_owned(),
                "n += {age: 99}, m.age = n.age + 10".to_owned(),
                format!("n.age = 99, m.age = n.age + 9 + {SUBQUERY}"),
                format!("n += {{age: 99}}, m.age = n.age + 9 + {SUBQUERY}"),
                format!("n:Extra, m.age = size(labels(n)) + 9 + {SUBQUERY}"),
            ] {
                let mut db = two_employees(temporal);
                let query = format!(
                    "MATCH (n:Emp {{name: 'a'}}), (m:Emp {{name: 'b'}}) DELETE n \
                     SET {sets}{skip} RETURN m.age AS a"
                );
                assert_eq!(
                    run(&mut db, &query),
                    [[Value::Int(11)]],
                    "{query} {temporal:?}"
                );
                assert_eq!(
                    run(&mut db, STORED),
                    [stored(11, "b")],
                    "{query} {temporal:?}"
                );
                assert_eq!(audits(&mut db), [[Value::Int(1)]], "{query} {temporal:?}");
            }
        }
    }
}

/// The same when the statement changed the node before it deleted it, by the
/// name deleted, by another, or in a loop that leaves the row as matched: the
/// version it opened is in the history, ended by the tombstone. Bug prevented:
/// the tombstone replaced that version when the row did not name it.
#[test]
fn a_changed_and_deleted_node_keeps_both_in_its_history() {
    for statement in [
        "MATCH (n:Emp {name: 'a'}) SET n.age = 7 DELETE n SET n.name = 'ghost'",
        "MATCH (n:Emp {name: 'a'}), (m:Emp {name: 'a'}) \
         SET n.age = 7 DELETE m SET n.name = 'ghost'",
        "MATCH (n:Emp {name: 'a'}) FOREACH (i IN [1] | SET n.age = 7) DELETE n \
         SET n.name = 'ghost'",
        "MATCH (n:Emp {name: 'a'}) UNWIND [1, 2] AS i SET n.age = 7 DELETE n \
         SET n.name = 'ghost'",
    ] {
        let mut db = two_employees(", valid_from: 1");
        run(&mut db, statement);
        assert_eq!(run(&mut db, STORED), [stored(2, "b")], "{statement}");
        let history = history_of_a(&db);
        let [matched, changed, tombstone] = history.as_slice() else {
            panic!("{statement}: {history:?}");
        };
        assert_eq!(matched[1], Some(Value::Int(1)), "{statement}");
        assert_eq!(matched[3], changed[2], "{statement}");
        assert_eq!(changed[0], Some(text("a")), "{statement}");
        assert_eq!(changed[1], Some(Value::Int(7)), "{statement}");
        assert_eq!(changed[3], tombstone[2], "{statement}");
        assert_eq!(tombstone[4], Some(Value::Bool(true)), "{statement}");
    }
}

/// A statement refused after it deleted a temporal node and set of it leaves
/// everything as it was.
#[test]
fn a_refusal_after_a_deletion_leaves_the_node() {
    let mut db = two_employees(", valid_from: 1");
    let refused = db
        .execute_cypher(
            "MATCH (n:Emp {name: 'a'}), (m:Emp {name: 'b'}) DELETE n \
             SET n.name = 'ghost', m.age = 'old'",
        )
        .expect_err("a STRING for an INT");
    assert!(refused.to_string().contains("age"), "{refused}");
    assert_eq!(run(&mut db, STORED), [stored(1, "a"), stored(2, "b")]);
    assert_eq!(versions(&db), 2);
    assert_eq!(audits(&mut db), [[Value::Int(0)]]);
    let by_name = "MATCH (n:Emp {name: 'a'}) RETURN n.age AS a, n.valid_to AS b";
    assert_eq!(run(&mut db, by_name), [[Value::Int(1), Value::Null]]);
}

/// A node taken out of a list is the version its row had bound, whatever way
/// it was carried there: a change of it opens the next version and tells the
/// triggers, as one through the name it was matched by does. Bug prevented:
/// the change was written nowhere, and the statement succeeded.
#[test]
fn a_node_out_of_a_list_is_changed_in_its_version() {
    for carried in [
        "UNWIND [n] AS x SET x.age = 7",
        "UNWIND [n] AS x SET x += {age: 7}",
        "UNWIND [n] AS x SET x.age = 7 ON VIOLATION SKIP",
        "UNWIND [n] AS x WITH x AS y SET y.age = 7",
        "UNWIND [n] AS x UNWIND [x] AS y SET y.age = 7",
        "WITH n AS m UNWIND [m] AS x SET x.age = 7",
        "WITH [n] AS ns UNWIND ns AS x SET x.age = 7",
        "WITH collect(n) AS ns UNWIND ns AS x SET x.age = 7",
        "WITH {one: n} AS held UNWIND [held.one] AS x SET x.age = 7",
        "UNWIND [y IN [n] WHERE y.age = 1] AS x SET x.age = 7",
        "FOREACH (x IN [n] | SET x.age = 7)",
        "WITH collect(n) AS ns FOREACH (x IN ns | SET x.age = 7)",
        "FOREACH (i IN [1] | FOREACH (x IN [n] | SET x.age = 7))",
        // Only the first of them opens a version.
        "UNWIND [n, n] AS x SET x.age = 7",
    ] {
        for temporal in ["", ", valid_from: 1"] {
            let mut db = two_employees(temporal);
            let query = format!("MATCH (n:Emp {{name: 'a'}}) {carried}");
            run(&mut db, &query);
            let changed = [stored(2, "b"), stored(7, "a")];
            assert_eq!(run(&mut db, STORED), changed, "{query} {temporal:?}");
            let events = if carried.contains("[n, n]") { 2 } else { 1 };
            assert_eq!(audits(&mut db), [[Value::Int(events)]], "{query}");
            if !temporal.is_empty() {
                let history = history_of_a(&db);
                let [matched, next] = history.as_slice() else {
                    panic!("{query}: {history:?}");
                };
                assert_eq!(matched[1], Some(Value::Int(1)), "{query}");
                assert_eq!(matched[3], next[2], "{query}");
                assert_eq!(next[3], None, "{query}");
            }
        }
    }
}

/// What a later stage reads of such a node is there as well, before and after
/// a change of it, and the other ways to change one reach it.
#[test]
fn a_node_out_of_a_list_shows_its_version() {
    for (carried, shown) in [
        ("UNWIND [n] AS x RETURN x.age AS a", Value::Int(1)),
        (
            "UNWIND [n] AS x SET x.age = 7 RETURN x.age AS a",
            Value::Int(7),
        ),
        (
            "UNWIND [n] AS x SET x.age = x.age + 1 RETURN x.age AS a",
            Value::Int(2),
        ),
        (
            "SET n.age = 7 WITH n UNWIND [n] AS x RETURN x.age AS a",
            Value::Int(7),
        ),
        (
            "FOREACH (i IN [1] | SET n.age = 7) WITH n UNWIND [n] AS x RETURN x.age AS a",
            Value::Int(7),
        ),
        ("RETURN [x IN [n] | x.age][0] AS a", Value::Int(1)),
        (
            "WITH collect(n) AS ns RETURN reduce(s = 0, x IN ns | s + x.age) AS a",
            Value::Int(1),
        ),
        (
            "UNWIND [n] AS x REMOVE x.age RETURN x.age AS a",
            Value::Null,
        ),
        // Under both names, since both bind the version.
        (
            "UNWIND [n] AS x SET x.age = 7 RETURN n.age AS a",
            Value::Int(7),
        ),
    ] {
        for temporal in ["", ", valid_from: 1"] {
            let mut db = two_employees(temporal);
            let query = format!("MATCH (n:Emp {{name: 'a'}}) {carried}");
            assert_eq!(
                run(&mut db, &query),
                [[shown.clone()]],
                "{query} {temporal:?}"
            );
        }
    }

    for temporal in ["", ", valid_from: 1"] {
        for deletes in [
            "UNWIND [n] AS x DELETE x",
            "WITH collect(n) AS ns FOREACH (x IN ns | DELETE x)",
            "UNWIND [n] AS x DELETE x SET x.name = 'ghost'",
            "DELETE n WITH n UNWIND [n] AS x SET x.name = 'ghost'",
        ] {
            let mut db = two_employees(temporal);
            let query = format!("MATCH (n:Emp {{name: 'a'}}) {deletes}");
            run(&mut db, &query);
            assert_eq!(
                run(&mut db, STORED),
                [stored(2, "b")],
                "{query} {temporal:?}"
            );
            assert_eq!(audits(&mut db), [[Value::Int(0)]], "{query} {temporal:?}");
        }
    }
}

/// The version is the one the row had bound, which an instant the statement
/// names may put in the past, not the one valid now.
#[test]
fn a_node_out_of_a_list_is_the_version_bound() {
    const PAST: &str = "MATCH (n:Emp) WHERE temporal_active_at(n, 50) AND n.name = 'a'";
    for list in ["UNWIND [n] AS x", "WITH collect(n) AS ns UNWIND ns AS x"] {
        let mut db = two_employees(", valid_from: 1");
        run(&mut db, "MATCH (n:Emp {name: 'a'}) SET n.age = 7");
        assert_eq!(audits(&mut db), [[Value::Int(1)]]);

        let read = format!("{PAST} {list} RETURN x.age AS a, x.valid_from AS b");
        assert_eq!(
            run(&mut db, &read),
            [[Value::Int(1), Value::Int(1)]],
            "{list}"
        );

        // The past version alone ends earlier.
        run(&mut db, &format!("{PAST} {list} SET x.valid_to = 100"));
        let history = history_of_a(&db);
        assert_eq!(history.len(), 2, "{list}: {history:?}");
        assert_eq!(history[0][3], Some(Value::Int(100)), "{list}");
        assert_eq!(history[1][1], Some(Value::Int(7)), "{list}");
        assert_eq!(history[1][3], None, "{list}");
        assert_eq!(audits(&mut db), [[Value::Int(2)]], "{list}");
    }
}

/// The number of a node's id is not the node: it is no other name of it, has
/// no part of it, and stands beside the node in one list as a number.
#[test]
fn the_number_of_an_id_does_not_name_its_version() {
    let mut db = two_employees(", valid_from: 1");
    let shown = run(
        &mut db,
        "MATCH (n:Emp {name: 'a'}) UNWIND [id(n)] AS x SET n.age = 7 \
         RETURN n.age AS a, x.age AS b, x = id(n) AS c",
    );
    let expected = [Value::Int(7), Value::Null, Value::Bool(true)];
    assert_eq!(shown, [expected]);
    assert_eq!(versions(&db), 3);
    assert_eq!(audits(&mut db), [[Value::Int(1)]]);

    let mixed = run(
        &mut db,
        "MATCH (n:Emp {name: 'a'}) UNWIND [n, id(n)] AS x RETURN x.name AS a",
    );
    assert_eq!(mixed, [[Value::Null], [text("a")]]);

    run(
        &mut db,
        "MATCH (n:Emp {name: 'a'}) UNWIND [id(n)] AS x SET x.age = 9",
    );
    assert_eq!(run(&mut db, STORED), [stored(2, "b"), stored(7, "a")]);
    assert_eq!(versions(&db), 3);
    assert_eq!(audits(&mut db), [[Value::Int(1)]]);
}

/// Nor does it name an ordinary node, which is stored by that very number: no
/// clause changes a record by it, and none tells a trigger. The node itself,
/// taken out of the same places, is changed, one of an undeclared type too. Bug
/// prevented: `UNWIND [id(n)] AS x SET x.age = 9` changed the node.
#[test]
fn a_number_is_not_the_node_stored_by_it() {
    for change in [
        "SET x.age = 9",
        "SET x.age = 9 ON VIOLATION SKIP",
        "SET x.age = 9, x.name = 'ghost' ON VIOLATION SKIP",
        "SET x += {age: 9}",
        "SET x = {name: 'ghost'}",
        "SET x:Extra",
        "REMOVE x.age",
        "DELETE x",
        "DETACH DELETE x",
        "CLONE NODE x AS c",
        "FOREACH (y IN [x] | SET y.age = 9)",
        "WITH x AS y SET y.age = 9",
    ] {
        for number in [
            "UNWIND [id(n)] AS x",
            "WITH id(n) AS x",
            "WITH n, id(n) AS x",
            "WITH collect(id(n)) AS ids UNWIND ids AS x",
            // What the statement names is no evidence, whatever the name.
            "WITH id(n) AS x, 'Emp' AS `x.__label__`",
        ] {
            let mut db = two_employees("");
            let query = format!("MATCH (n:Emp {{name: 'a'}}) {number} {change}");
            run(&mut db, &query);
            assert_eq!(
                run(&mut db, STORED),
                [stored(1, "a"), stored(2, "b")],
                "{query}"
            );
            assert_eq!(audits(&mut db), [[Value::Int(0)]], "{query}");
            let extra = run(&mut db, "MATCH (n:Extra) RETURN n.name AS a");
            assert!(extra.is_empty(), "{query}: {extra:?}");
        }
    }

    // Nor is a node merged with the one whose number it is given.
    for (other, left) in [("id(b)", 2), ("head([b])", 1)] {
        let mut db = two_employees("");
        let query = format!(
            "MATCH (a:Emp {{name: 'a'}}), (b:Emp {{name: 'b'}}) WITH a, {other} AS x \
             MERGE NODES (a, x) INTO a"
        );
        run(&mut db, &query);
        assert_eq!(run(&mut db, STORED).len(), left, "{query}");
    }

    // Beside the node itself in one list, only the node is changed.
    for list in ["[n, id(m)]", "[id(m), n]"] {
        for named in ["", "WITH x, 'Emp' AS `x.__label__` "] {
            let mut db = two_employees("");
            let query = format!(
                "MATCH (n:Emp {{name: 'a'}}), (m:Emp {{name: 'b'}}) \
                 UNWIND {list} AS x {named}SET x.age = 9"
            );
            run(&mut db, &query);
            assert_eq!(
                run(&mut db, STORED),
                [stored(2, "b"), stored(9, "a")],
                "{query}"
            );
            assert_eq!(audits(&mut db), [[Value::Int(1)]], "{query}");
        }
    }

    // Nor does a number end or open a version of a temporal one.
    for change in ["DELETE x", "SET x.age = 9", "SET x.valid_to = 5"] {
        let mut db = two_employees(", valid_from: 1");
        let before = versions(&db);
        let query = format!(
            "MATCH (n:Emp {{name: 'a'}}) \
             WITH id(n) AS x, 'Emp' AS `x.__label__`, 1 AS `x.valid_from` {change}"
        );
        run(&mut db, &query);
        assert_eq!(
            run(&mut db, STORED),
            [stored(1, "a"), stored(2, "b")],
            "{query}"
        );
        assert_eq!(versions(&db), before, "{query}");
        assert_eq!(audits(&mut db), [[Value::Int(0)]], "{query}");
    }

    for node in [
        "SET n.age = 9",
        "UNWIND [n] AS x SET x.age = 9",
        "WITH head([n]) AS x SET x.age = 9",
        "WITH n AS x SET x.age = 9",
        "FOREACH (x IN [n] | SET x.age = 9)",
    ] {
        let mut db = Database::open_in_memory().expect("open");
        run(&mut db, "CREATE (n:Bare {name: 'bare', age: 1})");
        run(&mut db, &format!("MATCH (n {{name: 'bare'}}) {node}"));
        let left = run(
            &mut db,
            "MATCH (n {name: 'bare'}) RETURN n.age AS a, labels(n) AS b",
        );
        assert_eq!(left.len(), 1, "{node}");
        assert_eq!(left[0][0], Value::Int(9), "{node}");
    }
}

/// A column a statement names as the engine names a node's own is another
/// column: `DELETE` ends the version bound as it does by the node's first name,
/// whichever of the two is written first, and both are read as given. Bug
/// prevented: the later of the two replaced the other, so the node was erased
/// with its history or not deleted at all.
#[test]
fn a_column_named_like_a_nodes_own_is_another_column() {
    for (value, column) in [("'Other'", "x.__label__"), ("7", "x.valid_from")] {
        let named = format!("{value} AS `{column}`");
        for items in [format!("n AS x, {named}"), format!("{named}, n AS x")] {
            let mut db = two_employees(", valid_from: 1");
            let query = format!("MATCH (n:Emp {{name: 'a'}}) WITH {items} DELETE x");
            run(&mut db, &query);
            assert_eq!(run(&mut db, STORED), [stored(2, "b")], "{query}");
            assert_eq!(audits(&mut db), [[Value::Int(0)]], "{query}");
            let history = history_of_a(&db);
            let [matched, tombstone] = history.as_slice() else {
                panic!("{query}: {history:?}");
            };
            assert_eq!(matched[0], Some(text("a")), "{query}");
            assert_eq!(matched[1], Some(Value::Int(1)), "{query}");
            assert_eq!(matched[2], Some(Value::Int(1)), "{query}");
            assert_eq!(matched[3], tombstone[2], "{query}");
            assert_eq!(matched[4], None, "{query}");
            assert_eq!(tombstone[4], Some(Value::Bool(true)), "{query}");

            let mut db = two_employees(", valid_from: 1");
            let query = format!(
                "MATCH (n:Emp {{name: 'a'}}) WITH {items} \
                 RETURN `{column}` AS a, labels(x) AS b, x.valid_from AS c"
            );
            let given = match value {
                "7" => Value::Int(7),
                _ => text("Other"),
            };
            let expected = vec![given, labels(&["Emp"]), Value::Int(1)];
            assert_eq!(run(&mut db, &query), [expected], "{query}");
        }
    }
}

/// A string is no relationship, whatever ends the statement names beside it;
/// the relationship itself is deleted by another name. Bug prevented: the
/// string deleted the relationship of its type between those nodes.
#[test]
fn a_string_beside_two_ends_is_not_their_relationship() {
    const BOUND: &str = "MATCH (a:Emp {name: 'a'})-[r:KNOWS]->(b:Emp {name: 'b'})";
    for (carried, left) in [
        (
            "WITH 'KNOWS' AS x, id(a) AS `x.__src__`, id(b) AS `x.__tgt__`",
            1,
        ),
        (
            "WITH id(a) AS `x.__src__`, id(b) AS `x.__tgt__`, 'KNOWS' AS x",
            1,
        ),
        ("WITH r AS x", 0),
    ] {
        let mut db = two_employees("");
        run(
            &mut db,
            "MATCH (a:Emp {name: 'a'}), (b:Emp {name: 'b'}) CREATE (a)-[:KNOWS]->(b)",
        );
        let query = format!("{BOUND} {carried} DELETE x");
        run(&mut db, &query);
        let count = "MATCH (:Emp)-[r:KNOWS]->(:Emp) RETURN count(r) AS a";
        assert_eq!(run(&mut db, count), [[Value::Int(left)]], "{query}");
        assert_eq!(
            run(&mut db, STORED),
            [stored(1, "a"), stored(2, "b")],
            "{query}"
        );
    }
}

/// A node a projection takes out of a list is the version its row had bound,
/// with what a later stage reads of it and what tells a change which it is.
/// Bug prevented: its properties read as NULL, so a change that reads one
/// stored NULL.
#[test]
fn a_projected_node_shows_its_version() {
    for temporal in ["", ", valid_from: 1"] {
        for (carried, shown, age) in [
            (
                "WITH head([n]) AS x SET x.age = x.age + 1 RETURN x.age AS a",
                2,
                2,
            ),
            (
                "WITH collect(n) AS ns WITH head(ns) AS x RETURN x.age AS a",
                1,
                1,
            ),
            ("WITH [n][0] AS x RETURN x.age AS a", 1, 1),
            ("WITH head([n]) AS x WITH x AS y RETURN y.age AS a", 1, 1),
            ("WITH head([n]) AS x SET x.age = 7 RETURN x.age AS a", 7, 7),
            (
                "SET n.age = 7 WITH head([n]) AS x SET x.age = x.age + 1 RETURN x.age AS a",
                8,
                8,
            ),
            (
                "WITH coalesce(null, n) AS x SET x += {age: x.age + 2} RETURN x.age AS a",
                3,
                3,
            ),
        ] {
            let mut db = two_employees(temporal);
            let query = format!("MATCH (n:Emp {{name: 'a'}}) {carried}");
            assert_eq!(
                run(&mut db, &query),
                [[Value::Int(shown)]],
                "{query} {temporal:?}"
            );
            let by_name = "MATCH (n:Emp {name: 'a'}) RETURN n.age AS a";
            assert_eq!(
                run(&mut db, by_name),
                [[Value::Int(age)]],
                "{query} {temporal:?}"
            );
        }
    }

    // A past version is read as it was, not as the node is now.
    let mut db = two_employees(", valid_from: 1");
    run(&mut db, "MATCH (n:Emp {name: 'a'}) SET n.age = 7");
    let past = "MATCH (n:Emp) WHERE temporal_active_at(n, 50) AND n.name = 'a' \
                WITH head([n]) AS x RETURN x.age AS a, x.valid_from AS b";
    assert_eq!(run(&mut db, past), [[Value::Int(1), Value::Int(1)]]);
}

/// The nodes and relationships a projection takes out of a path are read as
/// those an UNWIND of the path is. Bug prevented: their properties read as
/// NULL.
#[test]
fn a_projected_part_of_a_path_shows_what_is_stored() {
    for temporal in ["", ", valid_from: 1"] {
        for (carried, shown, age) in [
            ("WITH head(nodes(p)) AS x RETURN x.age AS a", 1, 1),
            ("WITH startNode(r) AS x RETURN x.age AS a", 1, 1),
            (
                "WITH head(nodes(p)) AS x SET x.age = x.age + 1 RETURN x.age AS a",
                2,
                2,
            ),
            ("WITH head(relationships(p)) AS r RETURN r.since AS a", 5, 1),
        ] {
            let mut db = two_employees(temporal);
            run(
                &mut db,
                "MATCH (n:Emp {name: 'a'}), (m:Emp {name: 'b'}) CREATE (n)-[:KNOWS {since: 5}]->(m)",
            );
            let query = format!("MATCH p = (n:Emp {{name: 'a'}})-[r:KNOWS]->(m:Emp) {carried}");
            assert_eq!(
                run(&mut db, &query),
                [[Value::Int(shown)]],
                "{query} {temporal:?}"
            );
            let by_name = "MATCH (n:Emp {name: 'a'}) RETURN n.age AS a";
            assert_eq!(
                run(&mut db, by_name),
                [[Value::Int(age)]],
                "{query} {temporal:?}"
            );
        }
    }
}

/// The nodes a list carries to a change are paid for by the statement: one it
/// has no memory for is refused whole.
#[test]
fn a_change_of_carried_nodes_stays_within_the_memory_of_its_statement() {
    let mut db = two_employees(", valid_from: 1");
    run(
        &mut db,
        "UNWIND range(1, 100) AS i CREATE (:Emp {name: 'many', age: 100 + i, valid_from: 1})",
    );
    let change = "MATCH (n:Emp {name: 'many'}) WITH collect(n) AS ns \
                  UNWIND ns AS x SET x.age = 7";
    db.set_query_memory_limit(16 * 1024).expect("limit");
    match db.execute_cypher(change) {
        Err(DatabaseError::Budget(_)) => {}
        other => panic!("not refused by the statement's memory: {other:?}"),
    }
    db.set_query_memory_limit(64 << 20).expect("limit");
    assert_eq!(versions(&db), 102);
    assert_eq!(audits(&mut db), [[Value::Int(0)]]);
    run(&mut db, change);
    assert_eq!(versions(&db), 202);
    let changed = "MATCH (n:Emp {name: 'many'}) WHERE n.age = 7 RETURN count(n) AS a";
    assert_eq!(run(&mut db, changed), [[Value::Int(100)]]);
    assert_eq!(audits(&mut db), [[Value::Int(100)]]);
}
