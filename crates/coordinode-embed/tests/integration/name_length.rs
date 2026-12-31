//! A name of the catalog is part of the keys its records are found by, and a
//! key holds no more than 65535 bytes. A name that leaves no room for the rest
//! of a key is refused where it is given: the store goes on answering, and
//! nothing of the statement is there after a reopen.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::panic::{AssertUnwindSafe, catch_unwind};

use coordinode_core::graph::intern::MAX_NAME_BYTES;
use coordinode_core::graph::types::Value;
use coordinode_embed::Database;

/// Past the limit, as long as a key may be, and longer than one.
const TOO_LONG: [usize; 3] = [MAX_NAME_BYTES + 1, 65_535, 1 << 16];

/// Statements that name one thing of the catalog, `NAME` in its place.
const STATEMENTS: [&str; 16] = [
    "CREATE (:NAME {a: 1})",
    "MATCH (n:Kept) SET n:NAME",
    "MATCH (n:Kept) SET n.NAME = 1",
    "CREATE NODE TYPE NAME WITH (a: INT)",
    "CREATE NODE TYPE Short IMPLIES (NAME) WITH (a: INT)",
    "MATCH (n:Kept) CREATE (n)-[:NAME]->(n)",
    "CREATE EDGE TYPE NAME",
    "CREATE INDEX NAME ON :Kept(a)",
    "CREATE UNIQUE INDEX NAME ON :Kept(a)",
    "CREATE VECTOR INDEX NAME ON :Kept(v)",
    "CREATE ENCRYPTED INDEX NAME ON :Kept(a)",
    "CREATE CONSTRAINT NAME FOR (n:Kept) REQUIRE n.a IS UNIQUE",
    "CREATE TRIGGER NAME ON :Kept CREATE BEFORE COMMIT EXECUTE CREATE (a:Log)",
    "CREATE TRIGGER kept ON :NAME CREATE BEFORE COMMIT EXECUTE CREATE (a:Log)",
    "CREATE TABLE NAME (id BIGINT PRIMARY KEY)",
    "CREATE TABLE NAME (id BIGINT PRIMARY KEY) STORAGE COLUMNAR",
];

fn nodes(db: &mut Database, pattern: &str) -> Option<Value> {
    db.execute_cypher(&format!("MATCH {pattern} RETURN count(n) AS c"))
        .expect("count")[0]
        .get("c")
        .cloned()
}

/// Bug prevented: the name reached the store as it was, whose writer panicked
/// on the key, taking the statement's thread with it.
#[test]
fn a_name_that_leaves_no_room_in_a_key_is_refused() {
    let mut wrong = Vec::new();
    for (len, statement) in TOO_LONG
        .iter()
        .flat_map(|len| STATEMENTS.iter().map(move |statement| (*len, *statement)))
    {
        let what = format!("{len}: {statement}");
        let asked = statement.replace("NAME", &"n".repeat(len));
        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = Database::open(dir.path()).expect("open");
        db.execute_cypher("CREATE (:Kept {a: 1})").expect("a node");
        match catch_unwind(AssertUnwindSafe(|| db.execute_cypher(&asked))) {
            Err(_) => {
                wrong.push(format!("{what}: panicked"));
                // Its locks may be held for good.
                std::mem::forget(db);
                continue;
            }
            Ok(Ok(_)) => wrong.push(format!("{what}: accepted")),
            Ok(Err(e)) => {
                let why = e.to_string();
                let expected =
                    format!("a name of {len} bytes is longer than the {MAX_NAME_BYTES}-byte limit");
                if !why.contains(&expected) {
                    let why: String = why.chars().take(200).collect();
                    wrong.push(format!("{what}: {why}"));
                }
            }
        }
        assert_eq!(nodes(&mut db, "(n)"), Some(Value::Int(1)), "{what}");
        drop(db);
        let mut db = Database::open(dir.path()).expect("reopen");
        assert_eq!(
            nodes(&mut db, "(n)"),
            Some(Value::Int(1)),
            "{what}, reopened"
        );
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Nothing carries a name no write can give: asking for it finds nothing.
#[test]
fn a_name_too_long_to_be_stored_names_nothing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.execute_cypher("CREATE (:Kept {a: 1})").expect("a node");
    for len in TOO_LONG {
        let name = "n".repeat(len);
        for pattern in ["(n:NAME)", "(n {NAME: 1})", "(n:Kept)-[:NAME]->()"] {
            assert_eq!(
                nodes(&mut db, &pattern.replace("NAME", &name)),
                Some(Value::Int(0)),
                "{len}: {pattern}"
            );
        }
    }
}

/// The longest name serves everything it may name: what is written under it
/// is found, before and after a reopen.
#[test]
fn the_longest_name_is_served() {
    let name = "n".repeat(MAX_NAME_BYTES);
    // A constraint's name is an index's too, and so its own.
    let other = "c".repeat(MAX_NAME_BYTES);
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for statement in [
        "CREATE NODE TYPE NAME WITH (NAME: INT)",
        "CREATE EDGE TYPE NAME",
        "CREATE INDEX NAME ON :NAME(NAME)",
        "CREATE CONSTRAINT OTHER FOR (n:NAME) REQUIRE n.NAME IS UNIQUE",
        "CREATE TRIGGER NAME ON :NAME CREATE BEFORE COMMIT EXECUTE CREATE (a:Log)",
        "CREATE (a:NAME {NAME: 1})-[:NAME]->(b:NAME {NAME: 2})",
    ] {
        let asked = statement.replace("NAME", &name).replace("OTHER", &other);
        db.execute_cypher(&asked).unwrap_or_else(|e| {
            let why: String = e.to_string().chars().take(300).collect();
            panic!("{statement}: {why}")
        });
    }
    let found = |db: &mut Database, what: &str| {
        for (pattern, count) in [
            ("(n:NAME)", 2),
            ("(n:NAME {NAME: 2})", 1),
            ("(n:NAME)-[:NAME]->(:NAME)", 1),
            ("(n:Log)", 2),
        ] {
            assert_eq!(
                nodes(db, &pattern.replace("NAME", &name)),
                Some(Value::Int(count)),
                "{what}: {pattern}"
            );
        }
    };
    found(&mut db, "written");
    drop(db);
    let mut db = Database::open(dir.path()).expect("reopen");
    found(&mut db, "reopened");
}
