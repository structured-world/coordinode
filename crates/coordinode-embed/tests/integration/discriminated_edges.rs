//! Relationships of a type identified by a property of its own: several of
//! them between one pair, each created, read, changed and deleted alone, and
//! each a relationship of its own on a path.

#![allow(clippy::expect_used, clippy::panic)]

use std::collections::HashMap;

use coordinode_core::graph::types::{PathRel, PathValue, Value};
use coordinode_embed::Database;
use coordinode_query::executor::Row;

/// Two identifiers of 16 bytes that differ in the last one, with a zero byte
/// and bytes no text has.
const FIRST: [u8; 16] = [0x3a, 0, 0xff, 0xfe, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 1];
const SECOND: [u8; 16] = [0x3a, 0, 0xff, 0xfe, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 2];
const THIRD: [u8; 16] = [9; 16];

const CREATE: &str = "MATCH (a:P {n: $from}), (b:P {n: $to}) \
                      CREATE (a)-[:CITES {fact_id: $id, weight: $weight}]->(b)";

fn id(bytes: &[u8]) -> Value {
    Value::Binary(bytes.to_vec())
}

fn text(value: &str) -> Value {
    Value::String(value.into())
}

fn params(given: &[(&str, Value)]) -> HashMap<String, Value> {
    given
        .iter()
        .map(|(name, value)| ((*name).to_string(), value.clone()))
        .collect()
}

/// A database with the nodes `a`, `b` and `c` and the types `CITES`,
/// identified by bytes, `KNOWS`, identified by text, and `LIKES`, of which a
/// pair has one.
fn open(dir: &std::path::Path) -> Database {
    let mut db = Database::open(dir).expect("open");
    for statement in [
        "CREATE EDGE TYPE CITES WITH (fact_id: BINARY NOT NULL, weight: INT) \
         DISCRIMINATED BY (fact_id)",
        "CREATE EDGE TYPE KNOWS WITH (context: STRING NOT NULL) DISCRIMINATED BY (context)",
        "CREATE EDGE TYPE LIKES",
        "CREATE (:P {n: 'a'}), (:P {n: 'b'}), (:P {n: 'c'})",
    ] {
        run(&mut db, statement, &[]);
    }
    db
}

fn run(db: &mut Database, statement: &str, given: &[(&str, Value)]) -> Vec<Row> {
    db.execute_cypher_with_params(statement, params(given))
        .unwrap_or_else(|e| panic!("{statement}: {e}"))
}

/// What refuses `statement`.
fn refusal(db: &mut Database, statement: &str, given: &[(&str, Value)]) -> String {
    match db.execute_cypher_with_params(statement, params(given)) {
        Ok(rows) => panic!("{statement} was not refused: {rows:?}"),
        Err(refused) => refused.to_string(),
    }
}

fn cite(db: &mut Database, from: &str, to: &str, fact: &[u8], weight: i64) {
    let given = [
        ("from", text(from)),
        ("to", text(to)),
        ("id", id(fact)),
        ("weight", Value::Int(weight)),
    ];
    run(db, CREATE, &given);
}

/// The values of `columns` in each row, in the order of the rows' values.
fn table(rows: &[Row], columns: &[&str]) -> Vec<Vec<Value>> {
    let mut table: Vec<Vec<Value>> = rows
        .iter()
        .map(|row| {
            columns
                .iter()
                .map(|c| row.get(*c).cloned().unwrap_or(Value::Null))
                .collect()
        })
        .collect();
    table.sort_by_key(|row| format!("{row:?}"));
    table
}

/// Every `CITES` relationship with its ends and weight, by a MATCH that names
/// the type; one that ranges over every type must give the same, from either
/// end.
fn cited(db: &mut Database) -> Vec<Vec<Value>> {
    let columns = ["from", "to", "id", "weight"];
    let returned = "RETURN x.n AS from, y.n AS to, r.fact_id AS id, r.weight AS weight";
    let named = run(db, &format!("MATCH (x:P)-[r:CITES]->(y:P) {returned}"), &[]);
    let named = table(&named, &columns);
    for pattern in ["(x:P)-[r]->(y:P)", "(y:P)<-[r]-(x:P)"] {
        let all = format!("MATCH {pattern} WHERE type(r) = 'CITES' {returned}");
        assert_eq!(table(&run(db, &all, &[]), &columns), named, "{all}");
    }
    named
}

/// What [`cited`] gives for one relationship.
fn row(from: &str, to: &str, fact: &[u8], weight: i64) -> Vec<Value> {
    vec![text(from), text(to), id(fact), Value::Int(weight)]
}

fn count(db: &mut Database, statement: &str) -> i64 {
    let rows = run(db, statement, &[]);
    match rows.first().and_then(|row| row.get("c")) {
        Some(Value::Int(count)) => *count,
        other => panic!("{statement}: {other:?}"),
    }
}

/// Two relationships of one pair are kept apart by their whole identifiers,
/// through a commit and a reopen; creating one again is the same one, with
/// what the later statement gave it.
#[test]
fn two_relationships_of_one_pair_are_kept_apart_across_a_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let mut db = open(dir.path());
        cite(&mut db, "a", "b", &FIRST, 1);
        cite(&mut db, "a", "b", &SECOND, 2);
        assert_eq!(
            cited(&mut db),
            [row("a", "b", &FIRST, 1), row("a", "b", &SECOND, 2)]
        );
        cite(&mut db, "a", "b", &FIRST, 7);
    }
    let mut db = Database::open(dir.path()).expect("reopen");
    let stored = [row("a", "b", &FIRST, 7), row("a", "b", &SECOND, 2)];
    assert_eq!(cited(&mut db), stored);
    // One of them is found by its identifier, and an undirected match gives
    // each once from an end.
    let one = run(
        &mut db,
        "MATCH (:P)-[r:CITES]->(:P) WHERE r.fact_id = $id RETURN r.weight AS weight",
        &[("id", id(&SECOND))],
    );
    assert_eq!(table(&one, &["weight"]), [[Value::Int(2)]]);
    for end in ["a", "b"] {
        let around = format!("MATCH (:P {{n: '{end}'}})-[r:CITES]-(:P) RETURN count(*) AS c");
        assert_eq!(count(&mut db, &around), 2, "{around}");
    }
}

/// A relationship without its identifier, or with a value that is not of the
/// identifier's type, is refused, and the statement writes nothing: neither
/// the relationship nor the nodes it would have made.
#[test]
fn a_relationship_without_a_proper_identifier_is_refused_whole() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open(dir.path());
    let missing = refusal(
        &mut db,
        "CREATE (:P {n: 'x'})-[:CITES {weight: 1}]->(:P {n: 'y'})",
        &[],
    );
    assert!(missing.contains("fact_id"), "{missing}");
    for wrong in [Value::Null, text("0123456789abcdef"), Value::Int(1)] {
        let refused = refusal(
            &mut db,
            "CREATE (:P {n: 'x'})-[:CITES {fact_id: $id}]->(:P {n: 'y'})",
            &[("id", wrong.clone())],
        );
        assert!(refused.contains("fact_id"), "{wrong:?}: {refused}");
    }
    assert_eq!(cited(&mut db), Vec::<Vec<Value>>::new());
    assert_eq!(count(&mut db, "MATCH (p:P) RETURN count(*) AS c"), 3);
}

/// SET and REMOVE change the relationship matched and no other, a whole
/// replacement included. What identifies it cannot be changed or removed.
#[test]
fn one_relationship_is_changed_and_its_identifier_never() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open(dir.path());
    cite(&mut db, "a", "b", &FIRST, 1);
    cite(&mut db, "a", "b", &SECOND, 2);
    let first = [("id", id(&FIRST)), ("other", id(&THIRD))];
    let matched = "MATCH (:P)-[r:CITES]->(:P) WHERE r.fact_id = $id";

    for (change, weight) in [
        ("SET r.weight = 10", Some(10)),
        ("SET r += {weight: 11}", Some(11)),
        ("SET r = {weight: 12}", Some(12)),
        ("REMOVE r.weight", None),
        ("SET r.weight = 13", Some(13)),
        ("SET r = {note: 'n'}", None),
    ] {
        run(&mut db, &format!("{matched} {change}"), &first[..1]);
        let weight = weight.map_or(Value::Null, Value::Int);
        let changed = vec![text("a"), text("b"), id(&FIRST), weight];
        assert_eq!(
            cited(&mut db),
            [changed, row("a", "b", &SECOND, 2)],
            "{change}"
        );
    }

    let before = cited(&mut db);
    for change in [
        "SET r.fact_id = $other",
        "SET r += {fact_id: $other}",
        "SET r = {fact_id: $other, weight: 5}",
        "REMOVE r.fact_id",
    ] {
        let refused = refusal(&mut db, &format!("{matched} {change}"), &first);
        assert!(refused.contains("never changes"), "{change}: {refused}");
        assert_eq!(cited(&mut db), before, "{change}");
    }
}

/// Deleting one relationship leaves the other and the pair's adjacency;
/// deleting the last one ends it. Deleting them all takes one statement.
#[test]
fn the_neighbour_stays_until_the_last_relationship_is_deleted() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open(dir.path());
    let delete = "MATCH (:P)-[r:CITES]->(:P) WHERE r.fact_id = $id DELETE r";
    let neighbours = "MATCH (:P {n: 'b'})<-[r:CITES]-(x:P) RETURN count(DISTINCT x) AS c";
    cite(&mut db, "a", "b", &FIRST, 1);
    cite(&mut db, "a", "b", &SECOND, 2);

    run(&mut db, delete, &[("id", id(&FIRST))]);
    assert_eq!(cited(&mut db), [row("a", "b", &SECOND, 2)]);
    assert_eq!(count(&mut db, neighbours), 1);
    // The deleted one is matched no more, so the statement does nothing.
    run(&mut db, delete, &[("id", id(&FIRST))]);
    assert_eq!(cited(&mut db), [row("a", "b", &SECOND, 2)]);
    // Still adjacent: neither node goes without its relationship.
    let refused = refusal(&mut db, "MATCH (p:P {n: 'b'}) DELETE p", &[]);
    assert!(refused.contains("DETACH DELETE"), "{refused}");

    run(&mut db, delete, &[("id", id(&SECOND))]);
    assert_eq!(cited(&mut db), Vec::<Vec<Value>>::new());
    assert_eq!(count(&mut db, neighbours), 0);

    cite(&mut db, "a", "b", &FIRST, 1);
    cite(&mut db, "a", "b", &SECOND, 2);
    run(&mut db, "MATCH (:P)-[r]->(:P) DELETE r", &[]);
    assert_eq!(cited(&mut db), Vec::<Vec<Value>>::new());
    run(&mut db, "MATCH (p:P {n: 'b'}) DELETE p", &[]);
    assert_eq!(count(&mut db, "MATCH (p:P) RETURN count(*) AS c"), 2);
}

/// Identifiers that begin one another, the empty one first, name different
/// relationships, and so do contexts that do or that hold a separator. A pair
/// keeps its one relationship of a type without an identifier beside them.
#[test]
fn identifiers_that_extend_one_another_name_different_relationships() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open(dir.path());
    let ids: [&[u8]; 5] = [&[], &[0], &[0, 0], b":", b"::"];
    for (weight, fact) in ids.iter().enumerate() {
        cite(&mut db, "a", "b", fact, weight as i64);
    }
    let contexts = ["", "work", "work:", "works"];
    let known = "MATCH (:P)-[r:KNOWS]->(:P) RETURN r.context AS context";
    let link = "MATCH (a:P {n: 'a'}), (b:P {n: 'b'})";
    for context in contexts {
        let given = [("context", text(context))];
        let create = format!("{link} CREATE (a)-[:KNOWS {{context: $context}}]->(b)");
        run(&mut db, &create, &given);
    }
    for _ in 0..2 {
        run(&mut db, &format!("{link} CREATE (a)-[:LIKES]->(b)"), &[]);
    }
    let of_a = "MATCH (:P {n: 'a'})-[r]->(:P) RETURN count(*) AS c";
    assert_eq!(count(&mut db, of_a), 5 + 4 + 1);

    // Each deletion takes exactly the one it names.
    for deleted in 0..ids.len() {
        let mut kept: Vec<Vec<Value>> = (deleted..ids.len())
            .map(|i| row("a", "b", ids[i], i as i64))
            .collect();
        kept.sort_by_key(|row| format!("{row:?}"));
        assert_eq!(cited(&mut db), kept);
        run(
            &mut db,
            "MATCH (:P)-[r:CITES]->(:P) WHERE r.fact_id = $id DELETE r",
            &[("id", id(ids[deleted]))],
        );
    }
    assert_eq!(
        table(&run(&mut db, known, &[]), &["context"]),
        contexts.map(|context| [text(context)])
    );
    run(
        &mut db,
        "MATCH (:P)-[r:KNOWS]->(:P) WHERE r.context = 'work' DELETE r",
        &[],
    );
    assert_eq!(
        table(&run(&mut db, known, &[]), &["context"]),
        ["", "work:", "works"].map(|context| [text(context)])
    );
    assert_eq!(count(&mut db, of_a), 3 + 1);
}

/// The id of each node, by its name.
fn node_ids(db: &mut Database) -> HashMap<String, u64> {
    run(db, "MATCH (p:P) RETURN p.n AS n, id(p) AS id", &[])
        .iter()
        .map(|row| match (row.get("n"), row.get("id")) {
            (Some(Value::String(name)), Some(Value::Int(id))) => (name.clone(), *id as u64),
            other => panic!("a named node: {other:?}"),
        })
        .collect()
}

/// The path along `nodes` over the `CITES` relationships identified by
/// `facts`, each stored in the direction it is walked.
fn path(ids: &HashMap<String, u64>, nodes: &[&str], facts: &[&[u8]]) -> Vec<Value> {
    let nodes: Vec<u64> = nodes.iter().map(|name| ids[*name]).collect();
    let rels = nodes
        .windows(2)
        .zip(facts)
        .map(|(ends, fact)| PathRel {
            edge_type: "CITES".into(),
            source: ends[0],
            target: ends[1],
            discriminator: Some(id(fact)),
        })
        .collect();
    vec![Value::Path(PathValue { nodes, rels })]
}

/// Paths over different relationships of one pair are different paths, where
/// they part on a middle hop as well: each is given, with the identifier of
/// every relationship on it, and counted; the node they end at is one.
#[test]
fn paths_over_different_relationships_of_a_pair_are_all_given() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open(dir.path());
    cite(&mut db, "a", "b", &FIRST, 1);
    cite(&mut db, "a", "b", &SECOND, 2);
    cite(&mut db, "b", "c", &THIRD, 3);
    let ids = node_ids(&mut db);

    let to =
        |end: &str, hops: &str| format!("(a:P {{n: 'a'}})-[:CITES{hops}]->(z:P {{n: '{end}'}})");
    for hops in ["*2..3", "*2..2", "*1..3", "*1.."] {
        let pattern = to("c", hops);
        for distinct in ["", "DISTINCT "] {
            let paths = run(
                &mut db,
                &format!("MATCH p = {pattern} RETURN {distinct}p"),
                &[],
            );
            assert_eq!(
                table(&paths, &["p"]),
                [
                    path(&ids, &["a", "b", "c"], &[&FIRST, &THIRD]),
                    path(&ids, &["a", "b", "c"], &[&SECOND, &THIRD]),
                ],
                "{pattern} {distinct}"
            );
        }
        let all = format!("MATCH {pattern} RETURN count(*) AS c");
        assert_eq!(count(&mut db, &all), 2, "{all}");
        let ends = format!("MATCH {pattern} RETURN count(DISTINCT z) AS c");
        assert_eq!(count(&mut db, &ends), 1, "{ends}");
    }

    // One hop of a named path tells them apart too.
    let paths = run(
        &mut db,
        &format!("MATCH p = {} RETURN DISTINCT p", to("b", "*1..1")),
        &[],
    );
    assert_eq!(
        table(&paths, &["p"]),
        [
            path(&ids, &["a", "b"], &[&FIRST]),
            path(&ids, &["a", "b"], &[&SECOND]),
        ]
    );
    let named = run(
        &mut db,
        &format!(
            "MATCH p = {} UNWIND relationships(p) AS r RETURN r.discriminator AS id",
            to("b", "*1..1")
        ),
        &[],
    );
    assert_eq!(table(&named, &["id"]), [[id(&FIRST)], [id(&SECOND)]]);
}

/// A property map on a variable-length relationship holds on every
/// relationship of a path, the ones before the shortest length asked for
/// included: a path that starts over another relationship of the pair is not
/// given for its last one, and of two parallel ones only the one that has the
/// value is walked. A value from outside the pattern is read the same.
#[test]
fn a_filtered_path_has_the_value_on_every_relationship() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open(dir.path());
    cite(&mut db, "a", "b", &FIRST, 1);
    cite(&mut db, "a", "b", &SECOND, 2);
    cite(&mut db, "b", "c", &THIRD, 3);
    let ids = node_ids(&mut db);

    // The paths to `c`, anonymous relationship or named, all or distinct,
    // with the value as a parameter or as a variable bound before.
    fn paths(db: &mut Database, filter: &str, fact: &[u8]) -> Vec<Vec<Value>> {
        let given = [("id", id(fact))];
        let mut found: Option<Vec<Vec<Value>>> = None;
        for hops in ["*2..2", "*2..3", "*1..3"] {
            for name in ["", "r"] {
                for (outer, filter) in [
                    ("", filter.to_string()),
                    ("UNWIND [$id] AS wanted ", filter.replace("$id", "wanted")),
                ] {
                    let pattern =
                        format!("(a:P {{n: 'a'}})-[{name}:CITES{hops} {filter}]->(z:P {{n: 'c'}})");
                    for distinct in ["", "DISTINCT "] {
                        let query = format!("{outer}MATCH p = {pattern} RETURN {distinct}p");
                        let given = table(&run(db, &query, &given), &["p"]);
                        assert_eq!(
                            found.get_or_insert_with(|| given.clone()),
                            &given,
                            "{query}"
                        );
                    }
                    let query = format!("{outer}MATCH {pattern} RETURN count(*) AS c");
                    let counted = table(&run(db, &query, &given), &["c"]);
                    let paths = found.as_ref().map_or(0, Vec::len);
                    assert_eq!(counted, [[Value::Int(paths as i64)]], "{query}");
                }
            }
        }
        found.expect("every query ran")
    }

    let none = Vec::<Vec<Value>>::new();
    for fact in [&FIRST, &SECOND, &THIRD] {
        assert_eq!(paths(&mut db, "{fact_id: $id}", fact), none, "{fact:?}");
    }
    assert_eq!(paths(&mut db, "{weight: 3}", &THIRD), none);

    cite(&mut db, "b", "c", &FIRST, 1);
    let over_first = [path(&ids, &["a", "b", "c"], &[&FIRST, &FIRST])];
    assert_eq!(paths(&mut db, "{fact_id: $id}", &FIRST), over_first);
    assert_eq!(paths(&mut db, "{weight: 1}", &FIRST), over_first);
    assert_eq!(
        paths(&mut db, "{fact_id: $id, weight: 1}", &FIRST),
        over_first
    );
    assert_eq!(paths(&mut db, "{fact_id: $id, weight: 2}", &FIRST), none);
    assert_eq!(paths(&mut db, "{fact_id: $id}", &THIRD), none);

    // Without the map every combination is a path.
    let all = "MATCH (:P {n: 'a'})-[:CITES*2..2]->(:P {n: 'c'}) RETURN count(*) AS c";
    assert_eq!(count(&mut db, all), 4);
}

/// A path returns to where it started when a relationship leads there, and
/// is not empty then. It crosses no relationship twice, and may cross another
/// one of the same pair.
#[test]
fn a_path_crosses_a_relationship_once_and_may_cross_its_sibling() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open(dir.path());
    cite(&mut db, "a", "b", &FIRST, 1);
    cite(&mut db, "a", "b", &SECOND, 2);
    cite(&mut db, "b", "a", &THIRD, 3);
    let ids = node_ids(&mut db);
    let from_a = "MATCH p = (a:P {n: 'a'})-[:CITES*1..]->(z:P)";

    let back = run(&mut db, &format!("{from_a} WHERE z.n = 'a' RETURN p"), &[]);
    assert_eq!(
        table(&back, &["p"]),
        [
            path(&ids, &["a", "b", "a"], &[&FIRST, &THIRD]),
            path(&ids, &["a", "b", "a"], &[&SECOND, &THIRD]),
        ]
    );
    let there = run(&mut db, &format!("{from_a} WHERE z.n = 'b' RETURN p"), &[]);
    let mut expected = vec![
        path(&ids, &["a", "b"], &[&FIRST]),
        path(&ids, &["a", "b"], &[&SECOND]),
        path(&ids, &["a", "b", "a", "b"], &[&FIRST, &THIRD, &SECOND]),
        path(&ids, &["a", "b", "a", "b"], &[&SECOND, &THIRD, &FIRST]),
    ];
    expected.sort_by_key(|row| format!("{row:?}"));
    assert_eq!(table(&there, &["p"]), expected);

    // Walked against its direction, a relationship is still the one stored.
    let against = run(
        &mut db,
        "MATCH p = (z:P {n: 'b'})<-[:CITES*1..1]-(a:P) RETURN p",
        &[],
    );
    let Some(Value::Path(first)) = against.first().and_then(|row| row.get("p")) else {
        panic!("a path: {against:?}");
    };
    assert_eq!(first.nodes, [ids["b"], ids["a"]]);
    assert_eq!(
        (first.rels[0].source, first.rels[0].target),
        (ids["a"], ids["b"])
    );
}

/// The number of paths is what a MATCH counts for relationships without an
/// identifier as well: two ways round a diamond are two rows to its far
/// corner and to what lies behind it, and one node.
#[test]
fn paths_that_meet_go_on_separately() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open(dir.path());
    run(
        &mut db,
        "CREATE (s:Q {n: 's'}), (l:Q {n: 'l'}), (r:Q {n: 'r'}), (m:Q {n: 'm'}), (e:Q {n: 'e'}), \
         (s)-[:LIKES]->(l), (s)-[:LIKES]->(r), (l)-[:LIKES]->(m), (r)-[:LIKES]->(m), \
         (m)-[:LIKES]->(e)",
        &[],
    );
    for (end, hops) in [("m", "*2..2"), ("e", "*3..3"), ("e", "*1..5")] {
        let pattern = format!("(:Q {{n: 's'}})-[:LIKES{hops}]->(z:Q {{n: '{end}'}})");
        let all = format!("MATCH {pattern} RETURN count(*) AS c");
        assert_eq!(count(&mut db, &all), 2, "{all}");
        let ends = format!("MATCH {pattern} RETURN count(DISTINCT z) AS c");
        assert_eq!(count(&mut db, &ends), 1, "{ends}");
    }
    // A relationship of a node with itself is one, from whichever end.
    run(
        &mut db,
        "MATCH (e:Q {n: 'e'}) CREATE (e)-[:LIKES]->(e)",
        &[],
    );
    let around = "MATCH (:Q {n: 'e'})-[:LIKES*1..2]-(z:Q {n: 'e'}) RETURN count(*) AS c";
    assert_eq!(count(&mut db, around), 1);
}

/// The start of a variable-length pattern is the node matched, however far
/// its end lies: a row of a later hop once carried the node before the end
/// instead. Rows built in parallel and one by one agree.
#[test]
fn the_start_of_a_path_is_the_same_at_every_hop() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open(dir.path());
    cite(&mut db, "a", "b", &FIRST, 1);
    cite(&mut db, "b", "c", &SECOND, 2);
    run(
        &mut db,
        "MATCH (a:P {n: 'a'}), (b:P {n: 'b'}), (c:P {n: 'c'}) \
         CREATE (a)-[:LIKES]->(b), (b)-[:LIKES]->(c)",
        &[],
    );
    for threshold in [1, 1_000_000] {
        db.set_adaptive_parallel_threshold(threshold);
        for edge_type in ["CITES", "LIKES"] {
            for distinct in ["", "DISTINCT "] {
                let statement = format!(
                    "MATCH (s:P {{n: 'a'}})-[:{edge_type}*1..3]->(z:P) \
                     RETURN {distinct}s.n AS s, z.n AS z"
                );
                assert_eq!(
                    table(&run(&mut db, &statement, &[]), &["s", "z"]),
                    [[text("a"), text("b")], [text("a"), text("c")]],
                    "{statement}, parallel from {threshold}"
                );
            }
        }
    }
}

/// `count(DISTINCT z)` and `RETURN DISTINCT z` give the nodes that the rows
/// of every path name, the start among them where a cycle leads back to it:
/// over a triangle, or out and back over two relationships of one pair. A
/// single relationship is not walked back.
#[test]
fn distinct_ends_are_the_ends_of_all_paths() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open(dir.path());
    cite(&mut db, "a", "b", &FIRST, 1);
    cite(&mut db, "b", "c", &SECOND, 2);
    // What `from` reaches within `hops`, by each way of asking for it.
    fn ends(db: &mut Database, from: &str, hops: &str, filter: &str) -> Vec<Value> {
        let walk = format!("MATCH (:P {{n: '{from}'}})-[:CITES*{hops}]-(z:P) {filter}");
        let distinct = run(db, &format!("{walk} RETURN DISTINCT z.n AS n"), &[]);
        let distinct: Vec<Value> = table(&distinct, &["n"]).concat();
        let mut all = table(&run(db, &format!("{walk} RETURN z.n AS n"), &[]), &["n"]).concat();
        all.dedup();
        assert_eq!(distinct, all, "{walk}");
        let counted = count(db, &format!("{walk} RETURN count(DISTINCT z) AS c"));
        assert_eq!(counted, all.len() as i64, "{walk}");
        distinct
    }
    // A chain leads nowhere back.
    assert_eq!(ends(&mut db, "a", "1..5", ""), [text("b"), text("c")]);
    // Closed to a triangle, it does, in three hops and not in two.
    cite(&mut db, "c", "a", &THIRD, 3);
    assert_eq!(ends(&mut db, "a", "1..2", ""), [text("b"), text("c")]);
    assert_eq!(
        ends(&mut db, "a", "1..3", ""),
        [text("a"), text("b"), text("c")]
    );
    assert_eq!(
        ends(&mut db, "a", "1..3", "WHERE z.n <> 'b'"),
        [text("a"), text("c")]
    );
    // A second relationship of a pair leads back in two hops, from both ends.
    cite(&mut db, "a", "b", &SECOND, 4);
    for from in ["a", "b"] {
        assert_eq!(
            ends(&mut db, from, "1..2", ""),
            [text("a"), text("b"), text("c")]
        );
    }
    assert_eq!(ends(&mut db, "c", "1..2", ""), [text("a"), text("b")]);
}

/// DISTINCT over whole rows keeps two relationships of one pair apart though
/// their properties besides the identifier are equal, also when nothing after
/// the MATCH names the relationship, and over the end alone gives each node
/// once. The MATCH answers the same as the first clause and after an UNWIND.
#[test]
fn distinct_rows_keep_every_relationship_of_a_pair() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open(dir.path());
    cite(&mut db, "a", "b", &FIRST, 1);
    cite(&mut db, "a", "b", &SECOND, 1);
    cite(&mut db, "a", "c", &FIRST, 1);
    for before in ["", "UNWIND [1] AS i "] {
        let matched = format!("{before}MATCH (n:P {{n: 'a'}})-[r:CITES]->(z:P)");
        let counted =
            |distinct: &str| format!("{matched} WITH DISTINCT {distinct} RETURN count(*) AS c");

        // Asked first: no other statement has read the relationships yet.
        assert_eq!(count(&mut db, &counted("*")), 3, "{matched}: every row");
        for (distinct, rows) in [("r", 3), ("z", 2)] {
            assert_eq!(
                count(&mut db, &counted(distinct)),
                rows,
                "{matched}: {distinct}"
            );
            let returned = run(
                &mut db,
                &format!("{matched} RETURN DISTINCT {distinct}"),
                &[],
            );
            assert_eq!(returned.len() as i64, rows, "{matched}: {returned:?}");
        }

        // Which they are, by projections of their own.
        let each = run(
            &mut db,
            &format!("{matched} RETURN z.n AS to, r.fact_id AS id"),
            &[],
        );
        assert_eq!(
            table(&each, &["to", "id"]),
            [
                [text("b"), id(&FIRST)],
                [text("b"), id(&SECOND)],
                [text("c"), id(&FIRST)]
            ],
            "{matched}"
        );
        let ends = run(
            &mut db,
            &format!("{matched} RETURN DISTINCT z.n AS to"),
            &[],
        );
        assert_eq!(
            table(&ends, &["to"]),
            [[text("b")], [text("c")]],
            "{matched}"
        );
    }
}

/// A relationship to group by, or to count once, is that relationship: not
/// its type, not its pair and not its identifier alone. One matched several
/// times is still one, and what is carried past the grouping is its own, for
/// a SET as well. The type taken from it is one value.
#[test]
fn relationships_are_grouped_and_counted_by_their_identity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open(dir.path());
    cite(&mut db, "a", "b", &FIRST, 1);
    cite(&mut db, "a", "b", &SECOND, 2);
    let directed = "MATCH (:P)-[r:CITES]->(:P)";
    let grouped = "WITH r, count(*) AS n RETURN r.fact_id AS id, n";
    let counted = "RETURN count(DISTINCT r) AS c";

    assert_eq!(count(&mut db, &format!("{directed} {counted}")), 2);
    let one = Value::Int(1);
    assert_eq!(
        table(
            &run(&mut db, &format!("{directed} {grouped}"), &[]),
            &["id", "n"]
        ),
        [[id(&FIRST), one.clone()], [id(&SECOND), one]]
    );

    // The same identifier on another pair, and on this one the other way.
    cite(&mut db, "b", "c", &FIRST, 3);
    cite(&mut db, "b", "a", &FIRST, 4);
    // Each found twice: once more by an UNWIND, or from its other end.
    for twice in [
        "UNWIND [1, 2] AS i MATCH (:P)-[r:CITES]->(:P)",
        "MATCH (:P)-[r:CITES]-(:P)",
        "MATCH (:P)-[r]-(:P)",
        "MATCH (:P)-[x:CITES]-(:P) WITH x AS r",
    ] {
        assert_eq!(count(&mut db, &format!("{twice} RETURN count(r) AS c")), 8);
        assert_eq!(count(&mut db, &format!("{twice} {counted}")), 4, "{twice}");
        let distinct = format!("{twice} WITH DISTINCT r RETURN count(*) AS c");
        assert_eq!(count(&mut db, &distinct), 4, "{distinct}");
        let types = format!("{twice} RETURN count(DISTINCT type(r)) AS c");
        assert_eq!(count(&mut db, &types), 1, "{types}");
        let by_type = run(
            &mut db,
            &format!("{twice} RETURN type(r) AS t, count(*) AS n"),
            &[],
        );
        assert_eq!(
            table(&by_type, &["t", "n"]),
            [[text("CITES"), Value::Int(8)]]
        );
        for name in ["r", "r AS e"] {
            let e = name.rsplit(' ').next().unwrap_or(name);
            let query = format!(
                "{twice} WITH {name}, count(*) AS n RETURN {e}.fact_id AS id, {e}.weight AS w, n"
            );
            let two = Value::Int(2);
            assert_eq!(
                table(&run(&mut db, &query, &[]), &["id", "w", "n"]),
                [
                    vec![id(&FIRST), Value::Int(1), two.clone()],
                    vec![id(&FIRST), Value::Int(3), two.clone()],
                    vec![id(&FIRST), Value::Int(4), two.clone()],
                    vec![id(&SECOND), Value::Int(2), two],
                ],
                "{query}"
            );
        }
    }

    run(
        &mut db,
        "MATCH (:P)-[r:CITES]-(:P) WITH r, count(*) AS n SET r.weight = n",
        &[],
    );
    let mut changed = vec![
        row("a", "b", &FIRST, 2),
        row("a", "b", &SECOND, 2),
        row("b", "a", &FIRST, 2),
        row("b", "c", &FIRST, 2),
    ];
    changed.sort_by_key(|row| format!("{row:?}"));
    assert_eq!(cited(&mut db), changed);

    // A type with one relationship for a pair: one for each pair, and a row
    // without any is not counted.
    run(
        &mut db,
        "MATCH (a:P {n: 'a'}), (b:P {n: 'b'}), (c:P {n: 'c'}) \
         CREATE (a)-[:LIKES]->(b), (b)-[:LIKES]->(c)",
        &[],
    );
    let likes = "MATCH (p:P) OPTIONAL MATCH (p)-[r:LIKES]->(:P)";
    assert_eq!(count(&mut db, &format!("{likes} {counted}")), 2);
    let groups = run(
        &mut db,
        &format!("{likes} WITH r, count(*) AS n RETURN n"),
        &[],
    );
    assert_eq!(
        table(&groups, &["n"]),
        [[Value::Int(1)], [Value::Int(1)], [Value::Int(1)]]
    );
}

/// Deleting a node with its relationships takes every one of a pair, and
/// leaves those of its neighbour with others.
#[test]
fn a_node_deleted_with_its_relationships_takes_all_of_a_pair() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open(dir.path());
    cite(&mut db, "a", "b", &FIRST, 1);
    cite(&mut db, "a", "b", &SECOND, 2);
    cite(&mut db, "b", "c", &THIRD, 3);
    run(&mut db, "MATCH (p:P {n: 'a'}) DETACH DELETE p", &[]);
    assert_eq!(cited(&mut db), [row("b", "c", &THIRD, 3)]);
    // Nothing is left of the pair for a node to be attached to.
    let around = "MATCH (:P {n: 'b'})<-[r]-() RETURN count(*) AS c";
    assert_eq!(count(&mut db, around), 0);
}

/// A statement that would carry a node's relationships to another node does
/// not handle several of one pair yet: it is refused by the type's name and
/// identifier, before it changes anything.
#[test]
fn a_statement_moving_relationships_is_refused_whole() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open(dir.path());
    cite(&mut db, "a", "b", &FIRST, 1);
    cite(&mut db, "a", "b", &SECOND, 2);
    for statement in [
        "MATCH (a:P {n: 'a'}) CLONE NODE a AS x WITH EDGES",
        "MATCH (a:P {n: 'a'}), (c:P {n: 'c'}) MERGE NODES (c, a) INTO c \
         TRANSFER EDGES FROM a TO c",
        "MATCH (a:P {n: 'a'}), (c:P {n: 'c'}) REDIRECT EDGES FROM a TO c",
        "MATCH (a:P {n: 'a'}), (c:P {n: 'c'}) MERGE (a)-[r:CITES {fact_id: $id}]->(c)",
    ] {
        let refused = refusal(&mut db, statement, &[("id", id(&THIRD))]);
        assert!(refused.contains("'fact_id'"), "{statement}: {refused}");
        assert_eq!(
            cited(&mut db),
            [row("a", "b", &FIRST, 1), row("a", "b", &SECOND, 2)],
            "{statement}"
        );
        assert_eq!(count(&mut db, "MATCH (p:P) RETURN count(*) AS c"), 3);
    }
}

/// No statement writes a relationship of a temporal type with an identifier
/// of its own yet: naming the type is refused, and a MATCH of every type has
/// none of them to give.
#[test]
fn a_temporal_type_with_its_own_identifier_is_refused_by_name() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = open(dir.path());
    run(
        &mut db,
        "CREATE EDGE TYPE ASSERTS TEMPORAL DISCRIMINATED BY (fact_id) \
         WITH (fact_id: BINARY NOT NULL)",
        &[],
    );
    cite(&mut db, "a", "b", &FIRST, 1);
    for statement in [
        "MATCH (a:P {n: 'a'}), (b:P {n: 'b'}) \
         CREATE (a)-[:ASSERTS {fact_id: $id, valid_from: 1}]->(b)",
        "MATCH (:P)-[r:ASSERTS]->(:P) RETURN r",
    ] {
        let refused = refusal(&mut db, statement, &[("id", id(&SECOND))]);
        assert!(refused.contains("'fact_id'"), "{statement}: {refused}");
    }
    assert_eq!(
        count(&mut db, "MATCH (:P)-[r]->(:P) RETURN count(*) AS c"),
        1
    );
}
