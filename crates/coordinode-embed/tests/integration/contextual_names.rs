//! Schemas, indexes, constraints and data whose names are words of the
//! language or are written in backticks: a definition and every statement that
//! uses it mean the same name, whichever way each of them spells it.

#![allow(clippy::expect_used, clippy::panic)]

use std::collections::HashMap;

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;
use coordinode_embed::db::DatabaseError;
use coordinode_query::executor::Row;

fn open() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    (db, dir)
}

fn run_with(db: &mut Database, statement: &str, given: &[(&str, Value)]) -> Vec<Row> {
    let params: HashMap<String, Value> = given
        .iter()
        .map(|(name, value)| ((*name).to_string(), value.clone()))
        .collect();
    db.execute_cypher_with_params(statement, params)
        .unwrap_or_else(|e| panic!("{statement}: {e}"))
}

fn run(db: &mut Database, statement: &str) -> Vec<Row> {
    run_with(db, statement, &[])
}

fn refusal(db: &mut Database, statement: &str) -> String {
    match db.execute_cypher(statement) {
        Ok(rows) => panic!("{statement} was not refused: {rows:?}"),
        Err(refused) => refused.to_string(),
    }
}

/// The values of `columns` in each row, in the order of the rows.
fn table(rows: &[Row], columns: &[&str]) -> Vec<Vec<Value>> {
    rows.iter()
        .map(|row| {
            columns
                .iter()
                .map(|c| {
                    row.get(*c)
                        .cloned()
                        .unwrap_or_else(|| panic!("no column {c} in {row:?}"))
                })
                .collect()
        })
        .collect()
}

fn ints(values: &[i64]) -> Vec<Vec<Value>> {
    values.iter().map(|v| vec![Value::Int(*v)]).collect()
}

fn text(value: &str) -> Value {
    Value::String(value.into())
}

/// Declares `label` with the integer `property`, writes and reads it before
/// and after `index` covers it, and drops the index. Every name comes in the
/// two spellings of `names`, the definitions in the first and the reads in
/// both; the plan must name the bare spelling.
fn life_of(label: [&str; 2], property: [&str; 2], index: [&str; 2], bare: [&str; 3]) {
    let (mut db, _dir) = open();
    run(
        &mut db,
        &format!("CREATE NODE TYPE {} WITH ({}: INT)", label[0], property[0]),
    );
    for value in [3, 1, 2] {
        run_with(
            &mut db,
            &format!("CREATE (:{} {{{}: $value}})", label[1], property[1]),
            &[("value", Value::Int(value))],
        );
    }

    let selective = |l: usize, p: usize| {
        format!(
            "MATCH (n:{}) WHERE n.{} = $where RETURN n.{} AS label",
            label[l], property[p], property[p]
        )
    };
    let answers = |db: &mut Database, stage: &str| {
        for (l, p) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            for (wanted, found) in [(2, ints(&[2])), (9, ints(&[]))] {
                let query = selective(l, p);
                let rows = run_with(db, &query, &[("where", Value::Int(wanted))]);
                assert_eq!(table(&rows, &["label"]), found, "{stage}: {query}");
            }
        }
    };
    let indexed = format!("IndexScan(n:{} ON {}({}))", bare[0], bare[2], bare[1]);

    answers(&mut db, "before the index");
    let plan = db.explain_cypher(&selective(0, 0)).expect("explain");
    assert!(!plan.contains("IndexScan"), "{plan}");

    run(
        &mut db,
        &format!(
            "CREATE INDEX {} ON :{}({})",
            index[0], label[1], property[0]
        ),
    );
    answers(&mut db, "with the index");
    for (l, p) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let query = selective(l, p);
        let plan = db.explain_cypher(&query).expect("explain");
        assert!(plan.contains(&indexed), "{query}\n{plan}");
    }

    // A change by parameter reaches the row and the index.
    run_with(
        &mut db,
        &format!(
            "MATCH (n:{}) WHERE n.{} = $where SET n.{} = $set",
            label[1], property[0], property[1]
        ),
        &[("where", Value::Int(3)), ("set", Value::Int(7))],
    );
    let every = format!(
        "MATCH (n:{}) WITH n.{} AS order RETURN order ORDER BY order",
        label[0], property[1]
    );
    assert_eq!(
        table(&run(&mut db, &every), &["order"]),
        ints(&[1, 2, 7]),
        "{every}"
    );
    for (wanted, found) in [(7, ints(&[7])), (3, ints(&[]))] {
        let rows = run_with(&mut db, &selective(0, 0), &[("where", Value::Int(wanted))]);
        assert_eq!(
            table(&rows, &["label"]),
            found,
            "after the change: {wanted}"
        );
    }

    run(&mut db, &format!("DROP INDEX {}", index[1]));
    answers(&mut db, "after the index");
    let plan = db.explain_cypher(&selective(0, 0)).expect("explain");
    assert!(!plan.contains("IndexScan"), "{plan}");
}

/// Declared bare and used in both spellings; the plain names are the control
/// that shows what the plan of the keywords must look like.
#[test]
fn names_that_are_keywords_are_declared_indexed_and_read() {
    life_of(
        ["Person", "Person"],
        ["age", "age"],
        ["by_age", "by_age"],
        ["Person", "age", "by_age"],
    );
    life_of(
        ["Return", "`Return`"],
        ["order", "`order`"],
        ["match", "`match`"],
        ["Return", "order", "match"],
    );
}

/// The same with the definitions in backticks and the uses bare.
#[test]
fn definitions_in_backticks_are_used_by_bare_names() {
    life_of(
        ["`Return`", "Return"],
        ["`order`", "order"],
        ["`match`", "match"],
        ["Return", "order", "match"],
    );
}

/// A name no bare word can spell: a space, a dash and a dot in it.
#[test]
fn names_with_other_characters_are_declared_indexed_and_read() {
    life_of(
        ["`Unit Price`", "`Unit Price`"],
        ["`in-stock.now`", "`in-stock.now`"],
        ["`by stock`", "`by stock`"],
        ["Unit Price", "in-stock.now", "by stock"],
    );
}

/// Letter case is part of a name, though it is none of a keyword.
#[test]
fn names_that_differ_in_case_stay_apart() {
    let (mut db, _dir) = open();
    run(
        &mut db,
        "CREATE NODE TYPE Set WITH (end: INT, `End`: INT, END: INT)",
    );
    run(&mut db, "CREATE NODE TYPE SET WITH (end: INT)");
    run(&mut db, "CREATE (:Set {end: 1, End: 2, `END`: 3})");
    run(&mut db, "CREATE (:SET {end: 4})");
    let columns = ["a", "b", "c"];
    let rows = run(
        &mut db,
        "MATCH (n:`Set`) RETURN n.`end` AS a, n.End AS b, n.END AS c",
    );
    assert_eq!(
        table(&rows, &columns),
        [vec![Value::Int(1), Value::Int(2), Value::Int(3)]]
    );
    let rows = run(&mut db, "MATCH (n:SET) RETURN n.end AS a");
    assert_eq!(table(&rows, &["a"]), ints(&[4]));
}

/// A constraint in backticks holds the bare spelling of what it names.
#[test]
fn a_constraint_in_backticks_holds_bare_writes() {
    let (mut db, _dir) = open();
    run(
        &mut db,
        "CREATE CONSTRAINT `for` FOR (`n`:`User`) REQUIRE n.`in` IS UNIQUE",
    );
    run(&mut db, "CREATE (:User {in: 1})");
    match db.execute_cypher("CREATE (:`User` {`in`: 1})") {
        Err(DatabaseError::UniqueViolation {
            index, property, ..
        }) => assert_eq!((index.as_str(), property.as_str()), ("for", "in")),
        other => panic!("expected a unique violation, got {other:?}"),
    }
    let count = "MATCH (n:User) RETURN count(n) AS count";
    assert_eq!(table(&run(&mut db, count), &["count"]), ints(&[1]));

    run(&mut db, "DROP CONSTRAINT for");
    run(&mut db, "CREATE (:User {in: 1})");
    assert_eq!(table(&run(&mut db, count), &["count"]), ints(&[2]));
}

/// The database must classify mutations before execution even when the
/// statement names a trigger or binds a node using a keyword.
#[test]
fn cached_statement_traits_distinguish_mutations_from_catalog_reads() {
    let (db, _dir) = open();
    for (text, writes) in [
        ("MATCH (a), (b) MERGE NODES (a, b) INTO a", true),
        (
            "CREATE TRIGGER match ON :Return CREATE AFTER COMMIT EXECUTE CREATE (:Log)",
            true,
        ),
        ("ALTER TRIGGER match DISABLE", true),
        ("DROP TRIGGER match", true),
        ("SHOW TRIGGERS", false),
        ("MATCH (return) RETURN return.order", false),
    ] {
        for _ in 0..2 {
            let traits = db.statement_traits(text, &|_| None).expect(text);
            assert_eq!(traits.writes, writes, "{text}");
        }
    }
}

/// The procedure's column `label` is returned bare, and through WITH.
#[test]
fn a_yielded_keyword_column_is_returned() {
    let (mut db, _dir) = open();
    run(&mut db, "CREATE (:Match {order: 1})");
    let created = run(&mut db, "CREATE INDEX lookup ON :Match(order)");
    let Some(Value::Int(operation)) = created[0].get("operation") else {
        panic!("missing build operation: {created:?}");
    };
    for query in [
        "CALL db.indexBuild($op) YIELD label RETURN label",
        "CALL db.indexBuild($op) YIELD label WITH label AS order RETURN order AS label",
        "CALL db.indexBuild($op) YIELD label AS `end` RETURN end AS label",
    ] {
        assert_eq!(
            table(
                &run_with(&mut db, query, &[("op", Value::Int(*operation))]),
                &["label"]
            ),
            [[text("Match")]],
            "{query}"
        );
    }
}

/// What a statement computes where a word could be read both ways.
#[test]
fn an_ambiguous_word_is_the_construct_and_a_quoted_one_the_name() {
    let (mut db, _dir) = open();
    run(
        &mut db,
        "CREATE (:N {when: true, end: 5, case: 2, map: {then: 6}})",
    );
    let rows = run(
        &mut db,
        "MATCH (n:N) RETURN CASE WHEN n.when THEN n.end ELSE 0 END AS searched, \
         CASE n.case WHEN 1 THEN 0 WHEN 2 THEN n.end END AS simple, \
         n.map.then AS nested, n {.end, case: n.case} AS projected, \
         n.missing IS NULL AS absent",
    );
    let projected = Value::Map(
        [
            ("end".to_string(), Value::Int(5)),
            ("case".to_string(), Value::Int(2)),
        ]
        .into_iter()
        .collect(),
    );
    assert_eq!(
        table(
            &rows,
            &["searched", "simple", "nested", "projected", "absent"]
        ),
        [vec![
            Value::Int(5),
            Value::Int(5),
            Value::Int(6),
            projected,
            Value::Bool(true),
        ]]
    );

    let rows = run(
        &mut db,
        "WITH 7 AS `true` RETURN `true` AS name, true AS value",
    );
    assert_eq!(
        table(&rows, &["name", "value"]),
        [[Value::Int(7), Value::Bool(true)]]
    );
}

/// Relationships of a type identified by its own property, declared and used
/// in each mixture of spellings: two between one pair stay two, and one that
/// lacks the identifying property is refused and changes nothing.
#[test]
fn an_edge_type_in_backticks_keeps_its_relationships_apart() {
    for (properties, discriminator, written) in [
        ("k: STRING NOT NULL, weight: INT", "k", "k"),
        ("`k`: STRING NOT NULL, `weight`: INT", "k", "k"),
        ("k: STRING NOT NULL, weight: INT", "`k`", "`k`"),
        ("`k`: STRING NOT NULL, weight: INT", "`k`", "k"),
    ] {
        let declared = format!(
            "CREATE EDGE TYPE `A B` WITH ({properties}) DISCRIMINATED BY ({discriminator})"
        );
        let (mut db, _dir) = open();
        run(&mut db, &declared);
        run(&mut db, "CREATE (:P {n: 1}), (:P {n: 2})");
        for (k, weight) in [("x", 1), ("y", 2)] {
            run_with(
                &mut db,
                &format!(
                    "MATCH (a:P {{n: 1}}), (b:P {{n: 2}}) \
                     CREATE (a)-[:`A B` {{{written}: $k, weight: $weight}}]->(b)"
                ),
                &[("k", text(k)), ("weight", Value::Int(weight))],
            );
        }
        let both = [
            vec![text("x"), Value::Int(1)],
            vec![text("y"), Value::Int(2)],
        ];
        let read = "MATCH (:P {n: 1})-[r:`A B`]->(:P {n: 2}) \
                    RETURN r.k AS key, r.`weight` AS weight ORDER BY key";
        assert_eq!(
            table(&run(&mut db, read), &["key", "weight"]),
            both,
            "{declared}"
        );

        let refused = refusal(
            &mut db,
            "MATCH (a:P {n: 1}), (b:P {n: 2}) CREATE (a)-[:`A B` {weight: 3}]->(b)",
        );
        assert!(refused.contains("'k'"), "{declared}: {refused}");
        assert_eq!(
            table(&run(&mut db, read), &["key", "weight"]),
            both,
            "{declared}"
        );
    }
}
