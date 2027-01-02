//! One path pattern crosses no relationship twice, however its hops are
//! written; another pattern may cross the same one again.

#![allow(clippy::expect_used, clippy::panic)]

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;
use coordinode_query::executor::Row;

/// `R`: 1 to 2, 2 to 3 and 4 to itself; `S`: 1 to 2.
const GRAPH: [&str; 5] = [
    "CREATE (:P {n: 1}), (:P {n: 2}), (:P {n: 3}), (:P {n: 4})",
    "MATCH (a:P {n: 1}), (b:P {n: 2}) CREATE (a)-[:R]->(b)",
    "MATCH (a:P {n: 2}), (b:P {n: 3}) CREATE (a)-[:R]->(b)",
    "MATCH (a:P {n: 4}) CREATE (a)-[:R]->(a)",
    "MATCH (a:P {n: 1}), (b:P {n: 2}) CREATE (a)-[:S {w: 1}]->(b)",
];

fn open(statements: &[&str]) -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    for statement in statements {
        run(&mut db, statement);
    }
    (db, dir)
}

fn run(db: &mut Database, statement: &str) -> Vec<Row> {
    db.execute_cypher(statement)
        .unwrap_or_else(|e| panic!("{statement}: {e}"))
}

fn number(row: &Row, column: &str) -> i64 {
    match row.get(column) {
        Some(Value::Int(n)) => *n,
        other => panic!("{column}: {other:?}"),
    }
}

/// The `n` of `a` and `c` in each row `returning` (`RETURN`, or `RETURN
/// DISTINCT`) gives for `matching`, sorted.
fn ends(db: &mut Database, matching: &str, returning: &str) -> Vec<(i64, i64)> {
    let rows = run(db, &format!("{matching} {returning} a.n AS a, c.n AS c"));
    let mut ends: Vec<_> = rows
        .iter()
        .map(|row| (number(row, "a"), number(row, "c")))
        .collect();
    ends.sort_unstable();
    ends
}

/// Assert that `matching` has the matches `expected`, returned as rows, as
/// distinct ones and as counts, read one after another and side by side.
fn assert_matches(db: &mut Database, matching: &str, expected: &[(i64, i64)]) {
    let mut distinct = expected.to_vec();
    distinct.dedup();
    for threshold in [1_000_000, 1] {
        db.set_adaptive_parallel_threshold(threshold);
        let rows = ends(db, matching, "RETURN");
        assert_eq!(rows, expected, "{matching} at {threshold}");
        let counted = run(db, &format!("{matching} RETURN count(*) AS n"));
        assert_eq!(
            number(&counted[0], "n"),
            expected.len() as i64,
            "{matching} counted at {threshold}"
        );
        let once = ends(db, matching, "RETURN DISTINCT");
        assert_eq!(once, distinct, "{matching}, distinct at {threshold}");
    }
}

/// There and back over the only relationship of two nodes is no match, with
/// the hops named or not, single or of several, and either way round; a
/// relationship of another type, or another one of the same, is.
#[test]
fn a_pattern_crosses_a_relationship_once() {
    const BOTH_WAYS: &[(i64, i64)] = &[(1, 3), (3, 1)];
    let (mut db, _dir) = open(&GRAPH);
    for (pattern, expected) in [
        ("(a:P)-[:R]-(b:P)-[:R]-(c:P)", BOTH_WAYS),
        ("(a:P)-[r:R]-(b:P)-[s:R]-(c:P)", BOTH_WAYS),
        ("(a:P)-[:R]-()-[:R]-(c:P)", BOTH_WAYS),
        ("(a:P)-[:R]->(b:P)<-[:R]-(c:P)", &[]),
        ("(a:P)<-[:R]-(b:P)-[:R]->(c:P)", &[]),
        // The relationship of 4 to itself is one as well.
        ("(a:P)-[:R]->(b:P)-[:R]->(c:P)", &[(1, 3)]),
        ("(a:P)-[:R*1..2]-(b:P)-[:R]-(c:P)", BOTH_WAYS),
        ("(a:P)-[:R]-(b:P)-[:R*1..2]-(c:P)", BOTH_WAYS),
        ("(a:P)-[:R*1..2]-(b:P)-[:R*1..2]-(c:P)", BOTH_WAYS),
        // Between the two of `R` stands one of another type.
        ("(a:P)-[:R]-(b:P)-[:S]-(x:P)-[:R]-(c:P)", &[(2, 3), (3, 2)]),
        ("(a:P)-[:R]-(b:P)-[:S]-(c:P)", &[(1, 1), (2, 2), (3, 1)]),
        ("(a:P)-[:R|S]-(b:P)-[:S]-(c:P)", &[(1, 1), (2, 2), (3, 1)]),
        (
            "(a:P)-[:R]-(b:P)-[]-(c:P)",
            &[(1, 1), (1, 3), (2, 2), (3, 1), (3, 1)],
        ),
    ] {
        assert_matches(&mut db, &format!("MATCH {pattern}"), expected);
    }
    // Walked from a node in the middle, both ways from it.
    assert_matches(
        &mut db,
        "MATCH (b:P {n: 2}) MATCH (a:P)-[:R]-(b)-[:R]-(c:P)",
        BOTH_WAYS,
    );
}

/// The rule is of one pattern: the next one, of the same MATCH or of another,
/// may cross the relationship again.
#[test]
fn another_pattern_crosses_the_relationship_again() {
    let (mut db, _dir) = open(&GRAPH);
    for matching in [
        "MATCH (a:P {n: 1})-[:R]->(b:P), (b)<-[:R]-(c:P)",
        "MATCH (a:P {n: 1})-[:R]->(b:P) MATCH (b)<-[:R]-(c:P)",
    ] {
        assert_matches(&mut db, matching, &[(1, 1)]);
    }
}

/// What the hops of a pattern tell each other takes nothing from a list of
/// nodes the row holds, whatever the list is called: its elements are nodes
/// after the pattern as before it. Bug prevented: a list called `crossed` came
/// out of a pattern of several hops as plain ids.
#[test]
fn a_list_of_nodes_goes_through_a_pattern_whatever_it_is_called() {
    let (mut db, _dir) = open(&GRAPH);
    for threshold in [1_000_000, 1] {
        db.set_adaptive_parallel_threshold(threshold);
        for name in ["crossed", "`crossed`", "met"] {
            for hops in [
                "(a)-[:R]->(b:P)-[:R]->(c:P)",
                "(a)-[:R]-(b:P)-[:R]-(c:P)",
                "(a)-[:R*1..2]-(b:P)-[:R]-(c:P)",
            ] {
                let query = format!(
                    "MATCH (a:P {{n: 1}}) WITH a, collect(a) AS {name} MATCH {hops} \
                     WITH c, head({name}) AS first RETURN c.n AS c, first.n AS first"
                );
                let rows = run(&mut db, &query);
                assert_eq!(rows.len(), 1, "{query}: {rows:?}");
                let found = (number(&rows[0], "c"), number(&rows[0], "first"));
                assert_eq!(found, (3, 1), "{query} at {threshold}");
            }
        }
    }
}

/// The relationships a pair has of a discriminated type are each crossed
/// once: two hops that the same one alone satisfies have no match. The
/// versions of a temporal one are one relationship.
#[test]
fn relationships_of_a_pair_are_told_apart_and_versions_are_not() {
    let (mut db, _dir) = open(&[
        "CREATE EDGE TYPE D WITH (k: STRING NOT NULL, color: STRING) DISCRIMINATED BY (k)",
        "CREATE EDGE TYPE E TEMPORAL WITH (valid_from: INT, valid_to: INT)",
        "CREATE (:P {n: 1}), (:P {n: 2})",
        "MATCH (a:P {n: 1}), (b:P {n: 2}) CREATE (a)-[:D {k: 'x', color: 'red'}]->(b)",
        "MATCH (a:P {n: 1}), (b:P {n: 2}) CREATE (a)-[:D {k: 'y', color: 'blue'}]->(b)",
        "MATCH (a:P {n: 1}), (b:P {n: 2}) CREATE (a)-[:E {valid_from: 1, valid_to: 5}]->(b)",
        "MATCH (a:P {n: 1}), (b:P {n: 2}) CREATE (a)-[:E {valid_from: 5, valid_to: 9}]->(b)",
    ]);
    const THERE_AND_BACK: &[(i64, i64)] = &[(1, 1), (2, 2)];
    for (pattern, expected) in [
        (
            "(a:P)-[:D]-(b:P)-[:D]-(c:P)",
            [(1, 1), (1, 1), (2, 2), (2, 2)].as_slice(),
        ),
        ("(a:P)-[:D {k: 'x'}]-(b:P)-[:D {color: 'red'}]-(c:P)", &[]),
        (
            "(a:P)-[:D {k: 'x'}]-(b:P)-[:D {color: 'blue'}]-(c:P)",
            THERE_AND_BACK,
        ),
        ("(a:P)-[:E]-(b:P)-[:E]-(c:P)", &[]),
        ("(a:P)-[:E]-(b:P)-[:E*1..2]-(c:P)", &[]),
    ] {
        assert_matches(&mut db, &format!("MATCH {pattern}"), expected);
    }
}

/// A CREATE names the nodes written without a variable for itself, and by no
/// name a variable can have: the relationship runs between the nodes it is
/// written between, and the variable stays the node it was given to.
#[test]
fn a_node_without_a_variable_takes_the_name_of_no_other() {
    for (create, linked) in [
        ("(`_#0_2`:A {n: 1})-[:R]->(:B {n: 2})", true),
        ("(:B {n: 2})<-[:R]-(`_#0_0`:A {n: 1})", true),
        ("(`_`:A {n: 1}), (:B {n: 2})", false),
    ] {
        let (mut db, _dir) = open(&[]);
        let variable = create.split('`').nth(1).expect("a quoted variable");
        let rows = run(
            &mut db,
            &format!("CREATE {create} RETURN `{variable}`.n AS n"),
        );
        assert_eq!(rows.len(), 1, "{create}");
        assert_eq!(number(&rows[0], "n"), 1, "{create}");
        let stored = ends(&mut db, "MATCH (a)-[:R]->(c)", "RETURN");
        let expected: &[(i64, i64)] = if linked { &[(1, 2)] } else { &[] };
        assert_eq!(stored, expected, "{create}");
        let labelled = ends(&mut db, "MATCH (a:A), (c:B)", "RETURN");
        assert_eq!(labelled, [(1, 2)], "{create}");
    }
}

/// A quoted name can be of any characters but a backtick, so none of them is
/// taken by what a statement keeps in its rows for itself.
#[test]
fn a_variable_of_any_name_stays_bound() {
    let (mut db, _dir) = open(&GRAPH);
    for (statement, expected) in [
        (
            "MATCH (a:P {n: 1})-[:R]-(`\u{0}crossed`:P)-[:R]-(c:P) \
             RETURN `\u{0}crossed`.n AS n",
            2,
        ),
        (
            "MATCH (`\u{0}edge`:P {n: 1})-[:S {w: 1}]->(b:P) RETURN `\u{0}edge`.n AS n",
            1,
        ),
        (
            "MERGE (`\u{0}crossed`:P {n: 5})-[:R]->(b:P {n: 6}) RETURN `\u{0}crossed`.n AS n",
            5,
        ),
    ] {
        let rows = run(&mut db, statement);
        assert_eq!(rows.len(), 1, "{statement:?}");
        assert_eq!(number(&rows[0], "n"), expected, "{statement:?}");
    }
}
